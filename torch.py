#!/usr/bin/env python3
"""
Neuromorphic Handoff Torch (Secured)
=====================================
Packages agent outputs into structured torches for cross-agent handoff.
Supports Hermes -> OpenCode -> GitHub Copilot storage pipeline.

Security fixes:
- Path traversal prevention
- Input validation
- Safe subprocess handling
- No shell injection

Usage:
    torch.py create <project> <files...>   - Create a new torch
    torch.py pack <project>                - Pack torch into git-ready archive
    torch.py commands <project>            - Output git commands for Copilot storage
    torch.py status <project>              - Show torch status
"""

import os
import sys
import json
import shutil
import hashlib
import subprocess
import re
from pathlib import Path
from datetime import datetime, timezone
from typing import List, Dict, Optional

TORCH_DIR = Path.home() / ".hermes" / "torches"
MAX_PROJECT_LEN = 64
MAX_FILE_COUNT = 100
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10MB
ALLOWED_FILENAME_CHARS = re.compile(r'^[a-zA-Z0-9_.\-]+$')

def validate_project_name(project: str) -> str:
    """Validate and sanitize project name"""
    if not project or len(project) > MAX_PROJECT_LEN:
        raise ValueError(f"Project name must be 1-{MAX_PROJECT_LEN} characters")
    if not re.match(r'^[a-zA-Z0-9_\-]+$', project):
        raise ValueError("Project name may only contain alphanumeric, underscore, hyphen")
    return project

def validate_file_path(file_path: str, base_dir: Path = None) -> Path:
    """Validate file path and prevent path traversal"""
    src = Path(file_path).resolve()
    
    if base_dir:
        try:
            src.relative_to(base_dir.resolve())
        except ValueError:
            raise ValueError(f"File path outside allowed directory: {file_path}")
    
    if not src.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    if not src.is_file():
        raise ValueError(f"Not a regular file: {file_path}")
    
    if src.stat().st_size > MAX_FILE_SIZE:
        raise ValueError(f"File too large (max {MAX_FILE_SIZE} bytes): {file_path}")
    
    # Validate filename
    if not ALLOWED_FILENAME_CHARS.match(src.name):
        raise ValueError(f"Invalid filename (only alphanumeric, underscore, dot, hyphen): {src.name}")
    
    return src

class TorchMetadata:
    """Metadata for a torch - describes the handoff context."""
    
    def __init__(self, project: str, files: List[str], description: str = ""):
        self.project = validate_project_name(project)
        self.files = files
        self.description = description[:500] if description else ""
        self.created_at = datetime.now(timezone.utc).isoformat()
        self.torch_id = self._generate_id()
        self.agents = ["Hermes"]
        self.file_count = len(files)
        
    def _generate_id(self) -> str:
        raw = f"{self.project}:{self.created_at}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]
    
    def to_dict(self) -> Dict:
        return {
            "torch_id": self.torch_id,
            "project": self.project,
            "description": self.description,
            "created_at": self.created_at,
            "agents": self.agents,
            "files": self.files,
            "file_count": len(self.files)
        }


class NeuromorphicTorch:
    """
    A torch is a packaged handoff bundle containing:
    - torch.toml (metadata)
    - files/ (payload)
    - handoff.md (instructions for next agent)
    """
    
    def __init__(self, project: str):
        self.project = validate_project_name(project)
        self.torch_root = TORCH_DIR / self.project
        self.metadata_file = self.torch_root / "torch.toml"
        self.files_dir = self.torch_root / "files"
        self.handoff_file = self.torch_root / "handoff.md"
        self.metadata: Optional[TorchMetadata] = None
        
    def create(self, files: List[str], description: str = "") -> Path:
        """Create a new torch from files."""
        if len(files) > MAX_FILE_COUNT:
            raise ValueError(f"Maximum {MAX_FILE_COUNT} files allowed")
        
        self.torch_root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.files_dir.mkdir(exist_ok=True, mode=0o700)
        
        copied = []
        for f in files:
            src = validate_file_path(f)
            dst = self.files_dir / src.name
            
            # Prevent overwriting
            if dst.exists():
                raise FileExistsError(f"File already exists in torch: {src.name}")
            
            shutil.copy2(src, dst)
            os.chmod(dst, 0o600)
            copied.append(str(dst.relative_to(self.torch_root)))
            print(f"[torch] Packed: {src.name}")
        
        self.metadata = TorchMetadata(self.project, copied, description)
        self._write_metadata()
        self._write_handoff()
        
        print(f"[torch] Created torch: {self.metadata.torch_id}")
        print(f"[torch] Location: {self.torch_root}")
        return self.torch_root
    
    def _write_metadata(self):
        assert self.metadata is not None
        # Escape TOML strings
        desc = self.metadata.description.replace('"', '\\"').replace('\n', '\\n')
        content = f"""# Torch Metadata
# Auto-generated by Neuromorphic Handoff

torch_id = "{self.metadata.torch_id}"
project = "{self.metadata.project}"
description = "{desc}"
created_at = "{self.metadata.created_at}"
agents = {json.dumps(self.metadata.agents)}
files = {json.dumps(self.metadata.files)}
file_count = {self.metadata.file_count}
"""
        self.metadata_file.write_text(content)
        os.chmod(self.metadata_file, 0o600)
    
    def _write_handoff(self):
        assert self.metadata is not None
        desc = self.metadata.description.replace('\n', '\n  ')
        content = f"""# Handoff: {self.metadata.project}
## Torch ID: {self.metadata.torch_id}

## Agent Chain
{chr(10).join(f"- {a}" for a in self.metadata.agents)}

## Description
{desc}

## Files in This Torch
{chr(10).join(f"- `{f}`" for f in self.metadata.files)}

## Instructions for Next Agent (Copilot)
1. Clone or pull the target repository
2. Copy files from `files/` into the repo at appropriate locations
3. Review changes and commit with message:
   ```
   feat: handoff torch {self.metadata.torch_id} - {self.metadata.project}
   
   Source: {self.metadata.agents[-1]} agent
   Files: {self.metadata.file_count}
   ```
4. Push to origin

## Context
This torch was generated at {self.metadata.created_at}.
"""
        self.handoff_file.write_text(content)
        os.chmod(self.handoff_file, 0o600)
    
    def pack(self) -> Path:
        if not self.torch_root.exists():
            raise FileNotFoundError(f"Torch not found: {self.torch_root}")
        
        archive_path = TORCH_DIR / f"{self.project}.torch"
        shutil.make_archive(
            str(archive_path.with_suffix("")),
            "gztar",
            root_dir=TORCH_DIR,
            base_dir=self.project
        )
        os.chmod(archive_path, 0o600)
        print(f"[torch] Packed: {archive_path}")
        return archive_path
    
    def git_commands(self, repo_url: str, branch: str = "main") -> List[str]:
        if not self.metadata:
            raise ValueError("Torch not created yet")
        
        # Validate repo URL
        if not re.match(r'^https?://[a-zA-Z0-9./\-_]+$', repo_url):
            raise ValueError("Invalid repo URL")
        if not re.match(r'^[a-zA-Z0-9_\-./]+$', branch):
            raise ValueError("Invalid branch name")
        
        commit_msg = (
            f"feat: handoff torch {self.metadata.torch_id} - {self.metadata.project}\n\n"
            f"Source: {self.metadata.agents[-1]} agent\n"
            f"Files: {self.metadata.file_count}\n"
            f"Torch: {self.metadata.torch_id}"
        )
        
        # Escape for shell safety
        safe_commit = commit_msg.replace('"', '\\"').replace('`', '\\`').replace('$', '\\$')
        safe_files_dir = str(self.files_dir).replace('"', '\\"')
        
        commands = [
            "# Neuromorphic Handoff - Git Commands for Copilot",
            f"# Torch: {self.metadata.torch_id}",
            f"# Project: {self.metadata.project}",
            "",
            f"git clone {repo_url} /tmp/handoff-repo",
            f"cd /tmp/handoff-repo",
            f"git checkout {branch}",
            "",
            "# Copy torch files into repo (adjust paths as needed)",
            f"cp -r {safe_files_dir}/* /tmp/handoff-repo/",
            "",
            "git add -A",
            f'git commit -m "{safe_commit}"',
            f"git push origin {branch}",
            "",
            "# Cleanup",
            "cd ~",
            "rm -rf /tmp/handoff-repo"
        ]
        return commands
    
    def status(self):
        if not self.torch_root.exists():
            print(f"[torch] No torch found for project: {self.project}")
            return
        
        print(f"[torch] Project: {self.project}")
        print(f"[torch] Location: {self.torch_root}")
        
        if self.metadata_file.exists():
            print(f"[torch] Metadata: present")
            print(self.metadata_file.read_text())
        else:
            print(f"[torch] Metadata: MISSING")
        
        if self.files_dir.exists():
            files = list(self.files_dir.iterdir())
            print(f"[torch] Files: {len(files)}")
            for f in files:
                size = f.stat().st_size
                print(f"  - {f.name} ({size} bytes)")
        
        if self.handoff_file.exists():
            print(f"[torch] Handoff: present")


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    try:
        if command == "create":
            if len(sys.argv) < 4:
                print("Usage: torch.py create <project> <file1> [file2...]")
                sys.exit(1)
            project = sys.argv[2]
            files = sys.argv[3:]
            description = input("Description (optional): ").strip()[:500] if sys.stdin.isatty() else ""
            
            torch = NeuromorphicTorch(project)
            torch.create(files, description)
        
        elif command == "pack":
            if len(sys.argv) < 3:
                print("Usage: torch.py pack <project>")
                sys.exit(1)
            project = sys.argv[2]
            torch = NeuromorphicTorch(project)
            torch.pack()
        
        elif command == "commands":
            if len(sys.argv) < 3:
                print("Usage: torch.py commands <project> [repo_url] [branch]")
                sys.exit(1)
            project = sys.argv[2]
            repo_url = sys.argv[3] if len(sys.argv) > 3 else "https://github.com/user/repo.git"
            branch = sys.argv[4] if len(sys.argv) > 4 else "main"
            
            torch = NeuromorphicTorch(project)
            torch.status()
            
            if torch.metadata:
                print("\n" + "="*60)
                print("GIT COMMANDS FOR COPILOT:")
                print("="*60)
                for cmd in torch.git_commands(repo_url, branch):
                    print(cmd)
        
        elif command == "status":
            if len(sys.argv) < 3:
                print("Usage: torch.py status <project>")
                sys.exit(1)
            project = sys.argv[2]
            torch = NeuromorphicTorch(project)
            torch.status()
        
        else:
            print(f"Unknown command: {command}")
            print(__doc__)
            sys.exit(1)
    
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        print(f"[torch] ERROR: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"[torch] UNEXPECTED ERROR: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()