#!/usr/bin/env python3
"""Tests for torch.py — bidirectional agent handoff system."""
import json
import os
import sys
import tarfile
import tempfile
import shutil
from pathlib import Path
from datetime import datetime, timezone

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import torch as torchmod
from torch import (
    NeuromorphicTorch,
    validate_project_name,
    validate_file_path,
    TORCH_DIR,
    ALLOWED_FILENAME_CHARS,
    TorchError,
    pack_torch,
    unpack_torch,
    deploy_torch,
    get_torch_status,
    list_torches,
)


@pytest.fixture(autouse=True)
def isolated_torch_dir(tmp_path, monkeypatch):
    """Point TORCH_DIR at a temp dir so tests never touch ~/.hermes/torches."""
    d = tmp_path / "torches"
    d.mkdir()
    monkeypatch.setattr(torchmod, "TORCH_DIR", d)
    return d


class TestValidateProjectName:
    def test_valid_name(self):
        assert validate_project_name("my-project") == "my-project"

    def test_valid_name_with_underscore(self):
        assert validate_project_name("my_project") == "my_project"

    def test_valid_name_with_numbers(self):
        assert validate_project_name("project123") == "project123"

    def test_rejects_empty(self):
        with pytest.raises(ValueError):
            validate_project_name("")

    def test_rejects_spaces(self):
        with pytest.raises(ValueError):
            validate_project_name("my project")

    def test_rejects_path_traversal(self):
        with pytest.raises(ValueError):
            validate_project_name("../etc/passwd")

    def test_rejects_special_chars(self):
        with pytest.raises(ValueError):
            validate_project_name("project;rm -rf /")

    def test_rejects_shell_metacharacters(self):
        with pytest.raises(ValueError):
            validate_project_name("project`whoami`")

    def test_rejects_dollar_sign(self):
        with pytest.raises(ValueError):
            validate_project_name("project$HOME")

    def test_rejects_overlong_name(self):
        with pytest.raises(ValueError):
            validate_project_name("a" * 100)


class TestValidateFilePath:
    def test_accepts_regular_file(self, tmp_path):
        f = tmp_path / "ok.txt"
        f.write_text("x")
        assert validate_file_path(str(f)).name == "ok.txt"

    def test_rejects_directory(self, tmp_path):
        with pytest.raises(ValueError):
            validate_file_path(str(tmp_path))

    def test_rejects_missing(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            validate_file_path(str(tmp_path / "nope.txt"))

    def test_rejects_bad_filename(self, tmp_path):
        bad = tmp_path / "bad;rm -rf.txt"
        bad.write_text("x")
        with pytest.raises(ValueError):
            validate_file_path(str(bad))

    def test_rejects_oversized_file(self, tmp_path):
        big = tmp_path / "big.bin"
        big.write_bytes(b"0" * (10 * 1024 * 1024 + 1))
        with pytest.raises(ValueError):
            validate_file_path(str(big))

    def test_rejects_outside_base_dir(self, tmp_path):
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        outside = tmp_path / "outside.txt"
        outside.write_text("x")
        with pytest.raises(ValueError):
            validate_file_path(str(outside), base_dir=allowed)


class TestNeuromorphicTorch:
    def test_create_torch(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        files = [tmp_path / "file1.txt", tmp_path / "file2.txt"]
        files[0].write_text("content1")
        files[1].write_text("content2")
        torch.create([str(f) for f in files], "test description")
        assert torch.project == "test-project"
        assert torch.torch_id is not None
        assert len(torch.torch_id) == 16

    def test_create_with_description(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "my description")
        assert torch.description == "my description"

    def test_create_without_description(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        assert torch.description == ""

    def test_create_copies_files(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        torch_dir = torchmod.TORCH_DIR / "test-project"
        assert (torch_dir / "files" / "file.txt").exists()
        assert (torch_dir / "files" / "file.txt").read_text() == "content"

    def test_create_writes_metadata(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "desc")
        torch_dir = torchmod.TORCH_DIR / "test-project"
        assert (torch_dir / "torch.toml").exists()
        assert (torch_dir / "handoff.md").exists()

    def test_create_rejects_nonexistent_file(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        with pytest.raises(FileNotFoundError):
            torch.create([str(tmp_path / "nonexistent.txt")])

    def test_create_rejects_directory(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        with pytest.raises(ValueError):
            torch.create([str(tmp_path)])

    def test_create_rejects_invalid_filename(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        bad_file = tmp_path / "file;rm -rf.txt"
        bad_file.write_text("content")
        with pytest.raises(ValueError):
            torch.create([str(bad_file)])

    def test_create_rejects_too_many_files(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        paths = []
        for i in range(101):
            p = tmp_path / f"f{i}.txt"
            p.write_text("x")
            paths.append(str(p))
        with pytest.raises(ValueError):
            torch.create(paths)

    def test_add_agent(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        torch.add_agent("Hermes")
        assert "Hermes" in torch.agents

    def test_add_agent_prevents_duplicates(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        torch.add_agent("Hermes")
        torch.add_agent("Hermes")
        assert torch.agents.count("Hermes") == 1

    def test_add_agent_rejects_empty(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        with pytest.raises(ValueError):
            torch.add_agent("   ")

    def test_add_file_to_existing(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f1 = tmp_path / "file1.txt"
        f1.write_text("content1")
        torch.create([str(f1)])
        f2 = tmp_path / "file2.txt"
        f2.write_text("content2")
        torch.add_file(str(f2))
        torch_dir = torchmod.TORCH_DIR / "test-project"
        assert (torch_dir / "files" / "file2.txt").exists()

    def test_get_status(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "test desc")
        torch.add_agent("Hermes")
        status = torch.get_status()
        assert status["project"] == "test-project"
        assert status["torch_id"] == torch.torch_id
        assert status["description"] == "test desc"
        assert status["agents"] == ["Hermes"]
        assert status["file_count"] == 1

    def test_load_existing(self, tmp_path):
        torch1 = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch1.create([str(f)], "desc")
        torch_id = torch1.torch_id
        torch2 = NeuromorphicTorch.load("test-project")
        assert torch2.torch_id == torch_id
        assert torch2.description == "desc"

    def test_load_nonexistent(self):
        with pytest.raises(FileNotFoundError):
            NeuromorphicTorch.load("nonexistent-project")


class TestAgentsRegression:
    """
    Regression tests for the agents-parsed-as-string bug.

    torch.toml stores `agents = ["Hermes"]` as a JSON array. Reading it with a
    plain key=value split turned it into the str "[]", so add_agent() raised
    "'str' object has no attribute 'append'" on every existing torch.
    """

    def test_agents_is_list_not_string(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        torch.add_agent("Hermes")
        reloaded = NeuromorphicTorch.load("test-project")
        assert isinstance(reloaded.agents, list)
        assert reloaded.agents == ["Hermes"]

    def test_reload_twice_keeps_agents(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        torch.add_agent("Hermes")
        torch.add_agent("opencode")
        reloaded = NeuromorphicTorch.load("test-project")
        reloaded.add_agent("copilot")
        final = NeuromorphicTorch.load("test-project")
        assert final.agents == ["Hermes", "opencode", "copilot"]

    def test_get_status_agents_is_list(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        torch.add_agent("Hermes")
        assert isinstance(torch.get_status()["agents"], list)

    def test_legacy_empty_agents_parses(self, tmp_path):
        """A torch.toml written by the buggy version has agents = "" -> []."""
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        torch.metadata_file.write_text(
            'torch_id = "abc123"\nproject = "test-project"\n'
            'description = ""\nagents = ""\n'
        )
        reloaded = NeuromorphicTorch.load("test-project")
        assert reloaded.agents == []
        reloaded.add_agent("Hermes")
        assert reloaded.agents == ["Hermes"]


class TestDescriptionEscaping:
    """Descriptions are written into TOML basic strings and must be escaped."""

    def test_quotes_in_description_roundtrip(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        desc = 'needs "sudo" for pacman'
        torch.create([str(f)], desc)
        reloaded = NeuromorphicTorch.load("test-project")
        assert reloaded.description == desc

    def test_newline_in_description_roundtrip(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        desc = "line one\nline two"
        torch.create([str(f)], desc)
        reloaded = NeuromorphicTorch.load("test-project")
        assert reloaded.description == desc

    def test_backslash_in_description_roundtrip(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        desc = r"path C:\Users\test"
        torch.create([str(f)], desc)
        reloaded = NeuromorphicTorch.load("test-project")
        assert reloaded.description == desc


class TestPackUnpack:
    def test_pack_creates_archive(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "desc")
        archive_path = pack_torch("test-project", str(tmp_path / "archive.tar.gz"))
        assert Path(archive_path).exists()
        assert Path(archive_path).stat().st_size > 0

    def test_unpack_restores_torch(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "desc")
        archive_path = pack_torch("test-project", str(tmp_path / "archive.tar.gz"))
        unpack_dir = tmp_path / "unpacked"
        unpack_dir.mkdir()
        unpack_torch(archive_path, str(unpack_dir))
        assert (unpack_dir / "test-project" / "torch.toml").exists()
        assert (unpack_dir / "test-project" / "files" / "file.txt").exists()

    def test_pack_nonexistent_project(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            pack_torch("nonexistent", str(tmp_path / "archive.tar.gz"))

    def test_unpack_rejects_path_traversal(self, tmp_path):
        """A crafted archive must not write outside the destination."""
        evil = tmp_path / "evil.tar.gz"
        payload = tmp_path / "payload.txt"
        payload.write_text("owned")
        with tarfile.open(evil, "w:gz") as tar:
            tar.add(str(payload), arcname="../../escaped.txt")
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(TorchError):
            unpack_torch(str(evil), str(out))
        assert not (tmp_path.parent / "escaped.txt").exists()

    def test_unpack_rejects_absolute_path(self, tmp_path):
        """
        tar.add() silently strips a leading '/', so the malicious member has to
        be built by hand for the absolute-path guard to be exercised.
        """
        evil = tmp_path / "evil-abs.tar.gz"
        target = "/tmp/opencode/torch-absolute-escape.txt"
        with tarfile.open(evil, "w:gz") as tar:
            info = tarfile.TarInfo(target)
            info.size = 5
            import io
            tar.addfile(info, io.BytesIO(b"owned"))
        with tarfile.open(evil, "r:gz") as tar:
            assert tar.getnames() == [target], "precondition: name kept absolute"
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(TorchError):
            unpack_torch(str(evil), str(out))
        assert not Path("/tmp/opencode/torch-absolute-escape.txt").exists()

    def test_unpack_rejects_symlink_member(self, tmp_path):
        evil = tmp_path / "evil-link.tar.gz"
        with tarfile.open(evil, "w:gz") as tar:
            info = tarfile.TarInfo("link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tar.addfile(info)
        out = tmp_path / "out"
        out.mkdir()
        with pytest.raises(TorchError):
            unpack_torch(str(evil), str(out))


class TestDeploy:
    def test_deploy_copies_to_repo(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "desc")
        repo = tmp_path / "repo"
        repo.mkdir()
        deploy_torch("test-project", str(repo))
        assert (repo / "file.txt").exists()
        assert (repo / ".opencode_session.md").exists()

    def test_deploy_nonexistent_project(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            deploy_torch("nonexistent", str(tmp_path))

    def test_deploy_nonexistent_repo(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)])
        with pytest.raises(FileNotFoundError):
            deploy_torch("test-project", str(tmp_path / "no-such-repo"))


class TestListTorches:
    def test_list_empty(self, tmp_path):
        result = list_torches()
        assert result == []

    def test_list_with_torches(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "desc")
        result = list_torches()
        assert len(result) == 1
        assert result[0]["project"] == "test-project"


class TestGetTorchStatus:
    def test_status_nonexistent(self):
        with pytest.raises(FileNotFoundError):
            get_torch_status("nonexistent")

    def test_status_returns_dict(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "desc")
        status = get_torch_status("test-project")
        assert isinstance(status, dict)
        assert status["project"] == "test-project"


class TestRepoIntegrations:
    """The repo's own bridges import these names; keep them importable."""

    def test_public_names_present(self):
        for name in (
            "NeuromorphicTorch", "validate_project_name", "TORCH_DIR",
            "ALLOWED_FILENAME_CHARS", "TorchError",
        ):
            assert hasattr(torchmod, name), f"missing export: {name}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
