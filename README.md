# Neuromorphic Handoff System

## Concept: Agent Torches

A **torch** is a structured handoff bundle that carries files + context between AI agents. Think of it as a "neural packet" — Hermes lights it, OpenCode carries it, Copilot stores it in git.

## Architecture

```
Hermes ──> Torch ──> OpenCode ──> Torch ──> Copilot ──> Git
   │          │           │          │           │         │
   │     [create]      [prepare]   [continue]  [store]   [push]
   │          │           │          │           │         │
   └── Uses `torch.py` to package files + metadata
        └──> ~/.hermes/torches/<project>/
```

## Tools

### `torch.py` — Hermes/Opencode Side

Single source of truth is `torch.py` in this repo. `~/.hermes/scripts/torch` is a
**symlink** to it, not a copy:

```bash
ls -l ~/.hermes/scripts/torch
# -> torch -> /home/livings/Projects/neuromorphic-handoff/torch.py
```

This is deliberate. An earlier copy drifted from the committed file until they
were two different implementations: the committed one exported a class the rest
of the repo did not import, and the deployed one had lost its size limits and
gained an unfiltered `tar.extractall()`. A symlink makes that class of bug
impossible. Edit here, and both paths change together.

If the repo moves, re-point with `./install.sh`.

```bash
# Create a torch (package files for handoff)
torch create darksouls-torch \
    ~/DarkSoulsRemakeTrilogy/Source/DarkSouls1/Public/DarkSouls1.Content.h \
    ~/DarkSoulsRemakeTrilogy/Source/DarkSouls1/Private/DarkSouls1.EngineSubsystems.cpp \
    --description "DS1 combat system"

# Record who has carried it
torch add-agent darksouls-torch opencode

# Add another payload file to an existing torch
torch add-file darksouls-torch ~/notes.md

# Pack / unpack for transport
torch pack darksouls-torch
torch unpack darksouls-torch.tar.gz

# Copy a torch's files into a repo and drop a session context file
torch deploy darksouls-torch /path/to/repo

# Inspect
torch status darksouls-torch   # JSON
torch list                     # all torches
```

Limits are enforced: 10MB per file, 100 files per torch.
`unpack` refuses absolute paths, `..` traversal, symlinks and device nodes.

### `opencode_bridge.py` — OpenCode Integration
Prepares a repo for OpenCode by loading torch files and creating a session context.

```bash
python3 opencode_bridge.py prepare darksouls-torch /path/to/repo
```

Then launch OpenCode in that repo:
```bash
cd /path/to/repo
opencode --prompt "Continue from handoff torch a14789c4bb153638"
```

### `copilot_bridge.py` — GitHub Copilot Integration
Generates ready-to-run commands for Copilot to apply a torch to git.

```bash
python3 copilot_bridge.py darksouls-torch https://github.com/user/repo.git main
```

Copilot can then:
1. Clone the repo
2. Copy files from `~/.hermes/torches/darksouls-torch/files/`
3. Commit with message: `feat: handoff torch a14789c4bb153638 - darksouls-torch`
4. Push to origin

### `handoff-to-opencode.sh` — Shell Wrapper
```bash
chmod +x handoff-to-opencode.sh
./handoff-to-opencode.sh darksouls-torch /path/to/repo "Continue implementation"
```

## Torch Structure

```
~/.hermes/torches/<project>/
├── torch.toml    # Metadata (ID, files, agents, timestamps)
├── handoff.md    # Instructions for next agent
└── files/        # Actual payload
    ├── file1.cpp
    ├── file2.h
    └── ...
```

## Example Workflows

### Hermes → OpenCode → Git
```bash
# Hermes creates torch
torch create ds1-combat \
    ~/DarkSoulsRemakeTrilogy/Source/SoulsEngine/Combat/Public/CombatManager.cpp \
    ~/DarkSoulsRemakeTrilogy/Source/SoulsEngine/Combat/Public/SoulsCombatComponent.h

# Hermes calls OpenCode to continue
handoff-to-opencode.sh ds1-combat ~/DarkSoulsRemakeTrilogy "Finish DS1 combat system"

# OpenCode picks up torch, modifies files
# User commits manually or via Copilot
```

### Hermes → Copilot → Git (Direct)
```bash
# Hermes creates torch
torch create dark-souls-remake ./src/*.cpp ./include/*.h

# Hermes asks Copilot to store it
# (Copilot can run: python3 copilot_bridge.py dark-souls-remake <repo> <branch>)
# Then execute the git commands it outputs
```

### OpenCode → Hermes → Copilot
```bash
# OpenCode finishes work, creates torch
torch create opus-completed ./src/*.cpp

# Hermes reads torch, passes to Copilot for git storage
python3 copilot_bridge.py opus-completed https://github.com/user/repo.git main
# → outputs: git clone, cp, git add, commit, push
```

## Agent Chain Tracking

Torches track which agents have handled them:
```toml
agents = ["Hermes", "OpenCode", "GitHub Copilot"]
```

This creates an audit trail and helps agents understand context lineage.

## Git Integration

### Commit Message Format
```
feat: handoff torch <torch_id> - <project>

Source: <agent_name> agent
Files: <count>
```

### Repository Structure
```
repo/
├── src/                    # Copilot copies torch files here
├── .hermes/torches/        # Optional: store torches in repo
│   └── <project>/
│       ├── torch.toml
│       ├── handoff.md
│       └── files/
└── ...
```

## Advanced: Automate with Cron

```bash
# Auto-handoff completed work every hour
0 * * * * torch pack darksouls-torch && \
         python3 copilot_bridge.py darksouls-torch https://github.com/user/repo.git main > \
         ~/.hermes/cron-output/ds-handoff-$(date +\%Y\%m\%d\%H).txt
```

## Privacy & Security

- Torches are stored locally in `~/.hermes/torches/`
- No telemetry, no external API calls
- All git operations are explicit and user-controlled
- Suitable for private repos (intricos777-dot)

## Future Enhancements

- [ ] WebSocket bridge for real-time agent-to-agent handoffs
- [ ] Encrypted torches for sensitive projects
- [ ] Torch merging (combine multiple handoffs)
- [ ] Visual torch graph (agent chain visualization)
- [ ] Integration with Hermes cron jobs for scheduled handoffs
