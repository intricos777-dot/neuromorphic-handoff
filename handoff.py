#!/usr/bin/env python3
"""
Neuromorphic Handoff Runner
============================
One-command handoff: Hermes -> OpenCode -> Copilot pipeline.

Usage:
    handoff.py hermes-to-opencode <project> <repo_path> [prompt]
    handoff.py hermes-to-copilot <project> <repo_url> [branch]
    handoff.py create <project> <files...>
"""

import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from torch import NeuromorphicTorch
from opencode_bridge import prepare_session
from copilot_bridge import main as copilot_main


def handoff_hermes_to_opencode(project: str, repo_path: str, prompt: str = ""):
    """Full Hermes -> OpenCode handoff."""
    print(f"[handoff] Hermes → OpenCode: {project}")
    
    # Step 1: Prepare OpenCode session
    session_file = prepare_session(project, repo_path)
    print(f"[handoff] Session ready: {session_file}")
    
    # Step 2: Launch OpenCode
    if prompt:
        print(f"[handoff] Launching OpenCode with prompt: {prompt}")
        try:
            result = subprocess.run(
                ["opencode", "--prompt", prompt],
                cwd=repo_path,
                check=False
            )
            print(f"[handoff] OpenCode exited: {result.returncode}")
        except FileNotFoundError:
            print("[handoff] ERROR: opencode not found in PATH")
            print("[handoff] Install: https://opencode.ai")
    else:
        print(f"[handoff] Ready. Run: cd {repo_path} && opencode")


def handoff_hermes_to_copilot(project: str, repo_url: str, branch: str = "main"):
    """Generate Copilot-ready git commands."""
    print(f"[handoff] Hermes → Copilot: {project}")
    
    # Temporarily replace sys.argv for copilot_bridge
    old_argv = sys.argv
    sys.argv = ["copilot_bridge.py", project, repo_url, branch]
    try:
        copilot_main()
    finally:
        sys.argv = old_argv


def create_torch(project: str, files: list, description: str = ""):
    """Create a new torch."""
    torch = NeuromorphicTorch(project)
    torch.create(files, description)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    command = sys.argv[1].lower()
    
    if command == "create":
        if len(sys.argv) < 4:
            print("Usage: handoff.py create <project> <file1> [file2...]")
            sys.exit(1)
        create_torch(sys.argv[2], sys.argv[3:])
    
    elif command == "hermes-to-opencode":
        if len(sys.argv) < 4:
            print("Usage: handoff.py hermes-to-opencode <project> <repo_path> [prompt]")
            sys.exit(1)
        project = sys.argv[2]
        repo_path = sys.argv[3]
        prompt = sys.argv[4] if len(sys.argv) > 4 else ""
        handoff_hermes_to_opencode(project, repo_path, prompt)
    
    elif command == "hermes-to-copilot":
        if len(sys.argv) < 4:
            print("Usage: handoff.py hermes-to-copilot <project> <repo_url> [branch]")
            sys.exit(1)
        project = sys.argv[2]
        repo_url = sys.argv[3]
        branch = sys.argv[4] if len(sys.argv) > 4 else "main"
        handoff_hermes_to_copilot(project, repo_url, branch)
    
    else:
        print(f"Unknown command: {command}")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
