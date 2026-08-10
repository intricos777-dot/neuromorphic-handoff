#!/usr/bin/env python3
"""
OpenCode Bridge
===============
Translates Hermes torches into OpenCode-compatible work sessions.

Usage:
    opencode_bridge.py prepare <project> <repo_path>
    opencode_bridge.py session <project> <repo_path> --prompt "Continue work"
"""

import sys
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

TORCH_DIR = Path.home() / ".hermes" / "torches"
SESSION_TEMPLATE = """# OpenCode Session - {project}
## Torch: {torch_id}
## Started: {timestamp}

## Context
{description}

## Files Loaded
{files}

## Next Steps
{prompt}
"""


def prepare_session(project: str, repo_path: str) -> Path:
    """Prepare OpenCode session from torch."""
    torch_path = TORCH_DIR / project
    if not torch_path.exists():
        raise FileNotFoundError(f"No torch: {torch_path}")
    
    repo = Path(repo_path)
    repo.mkdir(parents=True, exist_ok=True)
    
    # Copy torch files
    files_src = torch_path / "files"
    if files_src.exists():
        for f in files_src.iterdir():
            dst = repo / f.name
            if dst.exists():
                dst.unlink()
            shutil.copy2(f, dst)
            print(f"[opencode-bridge] Loaded: {f.name}")
    
    # Create session context file
    metadata_file = torch_path / "torch.toml"
    handoff_file = torch_path / "handoff.md"
    
    description = ""
    if handoff_file.exists():
        lines = handoff_file.read_text().splitlines()
        for line in lines:
            if line.startswith("## Description"):
                description = lines[lines.index(line) + 1] if len(lines) > lines.index(line) + 1 else ""
                break
    
    # Extract torch_id from handoff or metadata
    torch_id = "unknown"
    if metadata_file.exists():
        for line in metadata_file.read_text().splitlines():
            if line.startswith("torch_id"):
                torch_id = line.split("=")[1].strip().strip('"')
                break
    
    files_list = [f.name for f in files_src.iterdir()] if files_src.exists() else []
    
    session_content = SESSION_TEMPLATE.format(
        project=project,
        torch_id=torch_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
        description=description,
        files="\n".join(f"- `{f}`" for f in files_list),
        prompt="Continue from torch handoff"
    )
    
    session_file = repo / ".opencode_session.md"
    session_file.write_text(session_content)
    print(f"[opencode-bridge] Session file: {session_file}")
    return session_file


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "prepare":
        if len(sys.argv) < 4:
            print("Usage: opencode_bridge.py prepare <project> <repo_path>")
            sys.exit(1)
        prepare_session(sys.argv[2], sys.argv[3])
    
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
