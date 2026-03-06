# codex-to-claude

A Python tool that imports your [OpenAI Codex CLI](https://github.com/openai/codex) settings and conversation history into [Claude Code](https://claude.ai/code).

The tool also tries to preserve the original session timestamps for better discoverability.

## What it imports

**Settings** (`~/.codex/config.toml` → `~/.claude/settings.json`):
- MCP servers
- Personality → `customInstructions`
- Model name is noted with a suggested Claude equivalent (not auto-applied)

**Sessions** (`~/.codex/sessions/` → `~/.claude/projects/`):
- Full conversation history including tool calls, tool results, and reasoning
- Preserves project working directory, git branch, and message order
- Sessions are written as Claude-compatible `.jsonl` files and appear in `/history`

## Requirements

- Python 3.11+
- Claude Code installed (`~/.claude/` must exist)
- Codex CLI installed (`~/.codex/` must exist)

## Usage

```sh
# Import everything
python3 codex_to_claude.py

# Preview without writing anything
python3 codex_to_claude.py --dry-run

# Write output to ./inspect-output/ for inspection before committing
python3 codex_to_claude.py --inspect

# Only import sessions from a specific date onwards
python3 codex_to_claude.py --since 2026-01-01

# Only import sessions for a specific project
python3 codex_to_claude.py --project /path/to/your/project

# List all available Codex sessions
python3 codex_to_claude.py --list

# Import at most N sessions
python3 codex_to_claude.py --limit 10

# Re-import sessions that were already imported
python3 codex_to_claude.py --overwrite

# Import settings only / sessions only
python3 codex_to_claude.py --settings-only
python3 codex_to_claude.py --sessions-only
```

Then on a directory of a project that you have been already working using Codex, just do `claude --resume` and pick the session you want!

## How sessions are converted

Codex records sessions as a flat stream of events. This tool reconstructs them into the alternating `user` / `assistant` message chain that Claude expects:

| Codex event | Claude message |
|---|---|
| `event_msg/user_message` | `user` message (text) |
| `response_item/reasoning` | `assistant` message with `thinking` block |
| `response_item/function_call` | `assistant` message with `tool_use` block |
| `response_item/function_call_output` | `user` message with `tool_result` block |
| `event_msg/agent_message` | `assistant` message (final text) |

Sessions that were opened but never had a message sent are skipped with an explanation.

## Inspect mode

`--inspect` writes a complete import to `./inspect-output/` next to the script (mirroring the `~/.claude/` structure) without touching your real Claude data. The folder is wiped clean on every run.

```
inspect-output/
  settings.json
  projects/
    -Users-you-Development-myproject/
      <session-id>.jsonl
```

Once you're happy with the output, run without `--inspect` to write to `~/.claude/`.

## License

MIT
