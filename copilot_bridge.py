#!/usr/bin/env python3
"""
GitHub Copilot Handoff Bridge
==============================
Converts a torch into commands Copilot can execute for git storage.

Usage:
    copilot_bridge.py <project> [repo_url] [branch]
"""

import sys
from pathlib import Path

TORCH_DIR = Path.home() / ".hermes" / "torches"


def main():
    if len(sys.argv) < 2:
        print("Usage: copilot_bridge.py <project> [repo_url] [branch]")
        print("  repo_url defaults to https://github.com/user/repo.git")
        print("  branch defaults to main")
        sys.exit(1)
    
    project = sys.argv[1]
    repo_url = sys.argv[2] if len(sys.argv) > 2 else "https://github.com/user/repo.git"
    branch = sys.argv[3] if len(sys.argv) > 3 else "main"
    
    torch_path = TORCH_DIR / project
    if not torch_path.exists():
        print(f"Error: No torch found for project: {project}")
        sys.exit(1)
    
    # Read metadata
    metadata = {}
    metadata_file = torch_path / "torch.toml"
    if metadata_file.exists():
        for line in metadata_file.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                key, val = line.split("=", 1)
                metadata[key.strip()] = val.strip().strip('"')
    
    torch_id = metadata.get("torch_id", "unknown")
    
    print(f"""# GitHub Copilot Handoff: {project}
## Torch ID: {torch_id}

## Steps for Copilot

1. **Clone the repository**
   ```bash
   git clone {repo_url} /tmp/handoff-{project}
   cd /tmp/handoff-{project}
   git checkout {branch}
   ```

2. **Apply torch files**
   Copy these files from `~/.hermes/torches/{project}/files/` into the repo:
""")
    
    files_dir = torch_path / "files"
    if files_dir.exists():
        for f in sorted(files_dir.iterdir()):
            print(f"   - `{f.name}`")
    
    print(f"""
3. **Commit changes**
   ```bash
   git add -A
   git commit -m "feat: handoff torch {torch_id} - {project}"
   ```

4. **Push**
   ```bash
   git push origin {branch}
   ```

## Torch Details
- **Project:** {project}
- **Torch ID:** {torch_id}
- **Description:** {metadata.get('description', 'N/A')}
- **Files:** {metadata.get('file_count', '0')}
- **Created:** {metadata.get('created_at', 'unknown')}

## Agent Chain
{metadata.get('agents', '[]')}
""")


if __name__ == "__main__":
    main()
