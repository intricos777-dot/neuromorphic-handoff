#!/usr/bin/env python3
"""Tests for torch.py — bidirectional agent handoff system."""
import json
import os
import sys
import tempfile
import shutil
from pathlib import Path
from datetime import datetime, timezone

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from torch import (
    NeuromorphicTorch,
    validate_project_name,
    TORCH_DIR,
    ALLOWED_FILENAME_CHARS,
    TorchError,
    pack_torch,
    unpack_torch,
    deploy_torch,
    get_torch_status,
    list_torches,
)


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
        torch_dir = TORCH_DIR / "test-project"
        assert (torch_dir / "files" / "file.txt").exists()
        assert (torch_dir / "files" / "file.txt").read_text() == "content"

    def test_create_writes_metadata(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f = tmp_path / "file.txt"
        f.write_text("content")
        torch.create([str(f)], "desc")
        torch_dir = TORCH_DIR / "test-project"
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

    def test_add_file_to_existing(self, tmp_path):
        torch = NeuromorphicTorch("test-project")
        f1 = tmp_path / "file1.txt"
        f1.write_text("content1")
        torch.create([str(f1)])
        f2 = tmp_path / "file2.txt"
        f2.write_text("content2")
        torch.add_file(str(f2))
        torch_dir = TORCH_DIR / "test-project"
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


class TestListTorches:
    def test_list_empty(self, tmp_path, monkeypatch):
        monkeypatch.setattr("torch.TORCH_DIR", tmp_path)
        result = list_torches()
        assert result == []

    def test_list_with_torches(self, tmp_path, monkeypatch):
        monkeypatch.setattr("torch.TORCH_DIR", tmp_path)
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
