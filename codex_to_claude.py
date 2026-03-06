#!/usr/bin/env python3
"""
codex_to_claude.py — Import OpenAI Codex settings and sessions into Claude Code.

Reads from ~/.codex/ and writes to ~/.claude/.

Settings imported:
  - MCP servers       → ~/.claude/settings.json mcpServers
  - Personality hint  → ~/.claude/settings.json customInstructions

Sessions imported:
  - ~/.codex/sessions/<year>/<month>/<day>/rollout-*.jsonl
    → ~/.claude/projects/<encoded-cwd>/<session-id>.jsonl

Usage:
  python3 codex_to_claude.py                     # import everything
  python3 codex_to_claude.py --dry-run           # preview without writing
  python3 codex_to_claude.py --list              # list available sessions
  python3 codex_to_claude.py --since 2026-01-01  # filter by date
  python3 codex_to_claude.py --project /path     # filter by project path
  python3 codex_to_claude.py --limit 20          # cap number of sessions
  python3 codex_to_claude.py --settings-only     # skip sessions
  python3 codex_to_claude.py --sessions-only     # skip settings
  python3 codex_to_claude.py --overwrite         # re-import existing sessions
"""

import argparse
import json
import os
import sys
import tomllib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

# ── Constants ─────────────────────────────────────────────────────────────────

CODEX_HOME = Path.home() / ".codex"
CLAUDE_HOME = Path.home() / ".claude"

# Embedded in imported messages so Claude can identify their origin
IMPORTED_MODEL_LABEL = "codex-imported"

# Approximate Claude version string (cosmetic only)
CLAUDE_VERSION = "2.0.0"

# Codex payload event types to drop (noise / internal)
_SKIP_EVENT_MSG_TYPES = {"token_count", "entered_review_mode", "exited_review_mode"}
_SKIP_RESPONSE_ITEM_TYPES = {"ghost_snapshot"}

# Known OpenAI → Claude model suggestions (informational, not auto-applied)
MODEL_SUGGESTIONS: dict[str, str] = {
    "o3":           "claude-opus-4-6",
    "o4":           "claude-opus-4-6",
    "o1":           "claude-sonnet-4-6",
    "gpt-4o":       "claude-sonnet-4-6",
    "gpt-4":        "claude-sonnet-4-6",
    "gpt-4-turbo":  "claude-sonnet-4-6",
    "gpt-3.5":      "claude-haiku-4-5-20251001",
    "o4-mini":      "claude-haiku-4-5-20251001",
    "o3-mini":      "claude-haiku-4-5-20251001",
}

PERSONALITY_INSTRUCTIONS: dict[str, str] = {
    "pragmatic": "Be pragmatic and direct. Prefer working solutions over theory.",
    "concise":   "Be concise. Prefer short, focused responses.",
    "verbose":   "Be thorough and detailed in your responses.",
    "helpful":   "Be helpful and thorough in your explanations.",
    "creative":  "Embrace creative and lateral thinking when solving problems.",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _new_uuid() -> str:
    return str(uuid.uuid4())


def _payload_type(event: dict) -> Optional[str]:
    p = event.get("payload")
    return p.get("type") if isinstance(p, dict) else None


def _encode_path(path: str) -> str:
    """Convert /abs/path to -abs-path (Claude project dir naming convention)."""
    return path.replace("/", "-")


def _ensure_z(ts: str) -> str:
    """Ensure an ISO timestamp ends with Z."""
    if ts and not ts.endswith("Z") and "+" not in ts and ts:
        return ts + "Z"
    return ts


# ── Rollout parsing ───────────────────────────────────────────────────────────

def _parse_rollout_file(path: Path) -> list[dict]:
    events: list[dict] = []
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            raw = raw.strip()
            if raw:
                try:
                    events.append(json.loads(raw))
                except json.JSONDecodeError:
                    pass
    return events


def _extract_meta(events: list[dict]) -> Optional[dict]:
    for e in events:
        if e.get("type") == "session_meta":
            return e.get("payload", {})
    return None


def _filter_events(events: list[dict]) -> list[dict]:
    """Drop internal / noise events."""
    out = []
    for e in events:
        t = e.get("type")
        pt = _payload_type(e)
        if t == "session_meta":
            continue
        if t == "turn_context":
            continue
        if t == "event_msg" and pt in _SKIP_EVENT_MSG_TYPES:
            continue
        # agent_reasoning duplicates response_item/reasoning — drop it
        if t == "event_msg" and pt == "agent_reasoning":
            continue
        if t == "response_item" and pt in _SKIP_RESPONSE_ITEM_TYPES:
            continue
        out.append(e)
    return out


def _group_into_rounds(events: list[dict]) -> list[list[dict]]:
    """Split the flat event stream into per-turn rounds.

    Each round begins with an event_msg/user_message event.
    Events that appear before the first user_message (injected system context,
    environment snapshots, etc.) are discarded — they are not real conversation
    turns and would produce empty/spurious messages.
    """
    rounds: list[list[dict]] = []
    current: list[dict] = []
    found_first = False
    for e in events:
        if e.get("type") == "event_msg" and _payload_type(e) == "user_message":
            if found_first and current:
                rounds.append(current)
            found_first = True
            current = [e]
        elif found_first:
            current.append(e)
        # else: pre-conversation noise — drop
    if found_first and current:
        rounds.append(current)
    return rounds


# ── Round → Claude message conversion ─────────────────────────────────────────

def _convert_round(
    round_events: list[dict],
    session_id: str,
    cwd: str,
    git_branch: str,
    prev_uuid_ref: list,  # [str | None] — mutable single-element list as a ref
) -> list[dict]:
    """Convert one conversation round into a list of Claude-format message dicts.

    The round starts with a user_message event.  The rest of the events describe
    the agent's agentic loop: reasoning → tool calls → tool results → final text.

    Claude expects alternating user/assistant messages where tool_use blocks in
    an assistant message are answered by tool_result blocks in the very next user
    message.  We emit one (assistant + user) pair per tool call to preserve the
    intermediate reasoning faithfully.
    """
    messages: list[dict] = []

    # ── message factories ──────────────────────────────────────────────────────

    def _base(role: str, ts: str) -> tuple[dict, str]:
        mid = _new_uuid()
        msg: dict = {
            "parentUuid": prev_uuid_ref[0],
            "isSidechain": False,
            "userType": "external",
            "cwd": cwd,
            "sessionId": session_id,
            "version": CLAUDE_VERSION,
            "gitBranch": git_branch,
            "type": role,
            "uuid": mid,
            "timestamp": _ensure_z(ts),
        }
        prev_uuid_ref[0] = mid
        return msg, mid

    def emit_user(content, ts: str, source_assistant_uuid: Optional[str] = None) -> dict:
        msg, _ = _base("user", ts)
        msg["message"] = {"role": "user", "content": content}
        if source_assistant_uuid:
            msg["sourceToolAssistantUUID"] = source_assistant_uuid
            if isinstance(content, list) and len(content) == 1:
                msg["toolUseResult"] = content[0].get("content", "")
        return msg

    def emit_assistant(content, ts: str) -> tuple[dict, str]:
        msg, mid = _base("assistant", ts)
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        msg["message"] = {
            "id": "msg_" + mid.replace("-", "")[:20],
            "type": "message",
            "role": "assistant",
            "model": IMPORTED_MODEL_LABEL,
            "content": content,
        }
        return msg, mid

    # ── state ──────────────────────────────────────────────────────────────────

    # Blocks accumulating for the next assistant message
    pending_content: list[dict] = []
    # tool_result blocks accumulating for the next user message
    pending_results: list[dict] = []
    last_assistant_uuid: Optional[str] = None

    user_event = round_events[0]
    user_ts = user_event.get("timestamp", "")

    # Emit the user's message
    user_text = user_event.get("payload", {}).get("message", "")
    messages.append(emit_user(user_text, user_ts))

    # ── flush helpers ──────────────────────────────────────────────────────────

    def flush_assistant(ts: str) -> None:
        nonlocal last_assistant_uuid
        if pending_content:
            msg, mid = emit_assistant(list(pending_content), ts)
            messages.append(msg)
            last_assistant_uuid = mid
            pending_content.clear()

    def flush_results(ts: str) -> None:
        if pending_results:
            msg = emit_user(list(pending_results), ts, last_assistant_uuid)
            messages.append(msg)
            pending_results.clear()

    # ── process the rest of the round ─────────────────────────────────────────

    for e in round_events[1:]:
        t = e.get("type")
        payload = e.get("payload") if isinstance(e.get("payload"), dict) else {}
        pt = payload.get("type")
        ts = e.get("timestamp", user_ts)

        # ── reasoning block → thinking ─────────────────────────────────────────
        if t == "response_item" and pt == "reasoning":
            # New reasoning means a new assistant turn is starting; flush results
            flush_results(ts)
            summary = payload.get("summary", [])
            text = "\n".join(
                s.get("text", "") for s in summary
                if s.get("type") == "summary_text"
            ).strip()
            if text:
                pending_content.append({"type": "thinking", "thinking": text})

        # ── function call → tool_use ───────────────────────────────────────────
        elif t == "response_item" and pt in ("function_call", "custom_tool_call"):
            flush_results(ts)
            call_id = payload.get("call_id") or _new_uuid()
            name = payload.get("name", "unknown_tool")
            raw_args = payload.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {"raw": raw_args}
            pending_content.append({
                "type": "tool_use",
                "id": call_id,
                "name": name,
                "input": args,
            })

        # ── function call output → tool_result ────────────────────────────────
        elif t == "response_item" and pt in ("function_call_output", "custom_tool_call_output"):
            # Flush accumulated assistant content before the result
            flush_assistant(ts)
            call_id = payload.get("call_id", "")
            output = payload.get("output", "")
            pending_results.append({
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": str(output),
                "is_error": False,
            })

        # ── agent_message → final assistant text ──────────────────────────────
        elif t == "event_msg" and pt == "agent_message":
            flush_results(ts)
            flush_assistant(ts)
            text = payload.get("message", "")
            if text:
                msg, _ = emit_assistant([{"type": "text", "text": text}], ts)
                messages.append(msg)

        # ── turn aborted — flush whatever we have ─────────────────────────────
        elif t == "event_msg" and pt == "turn_aborted":
            flush_results(ts)
            flush_assistant(ts)

        # ── direct response_item/message (assistant role) ─────────────────────
        elif t == "response_item" and pt == "message":
            role = payload.get("role", "")
            if role == "assistant":
                for item in payload.get("content", []):
                    item_type = item.get("type", "")
                    if item_type in ("text", "output_text"):
                        text = item.get("text", "")
                        if text:
                            pending_content.append({"type": "text", "text": text})
            # role=user items are injected system context (AGENTS.md, env) — skip

    # Flush anything remaining at end-of-round
    flush_results(user_ts)
    flush_assistant(user_ts)

    return messages


# ── Full rollout conversion ───────────────────────────────────────────────────

def convert_rollout(events: list[dict]) -> "tuple[str, str, list[dict]] | tuple[None, str, None]":
    """Convert a full rollout event list into (session_id, cwd, claude_messages).

    Returns (None, reason, None) when the rollout cannot be imported.
    Returns (session_id, cwd, messages) on success.
    """
    meta = _extract_meta(events)
    if not meta:
        return None, "no session_meta found", None

    session_id: str = meta.get("id") or _new_uuid()
    cwd: str = meta.get("cwd", "")
    git: dict = meta.get("git") or {}
    git_branch: str = git.get("branch", "") if isinstance(git, dict) else ""

    filtered = _filter_events(events)
    rounds = _group_into_rounds(filtered)
    if not rounds:
        return None, "session opened but no messages were sent", None

    prev_uuid_ref: list = [None]
    all_messages: list[dict] = []

    for round_events in rounds:
        msgs = _convert_round(round_events, session_id, cwd, git_branch, prev_uuid_ref)
        all_messages.extend(msgs)

    if not all_messages:
        return None, "rounds produced no messages", None

    return session_id, cwd, all_messages


# ── Settings import ───────────────────────────────────────────────────────────

def import_settings(
    codex_home: Path,
    claude_home: Path,
    dry_run: bool = False,
    verbose: bool = False,
) -> None:
    config_path = codex_home / "config.toml"
    settings_path = claude_home / "settings.json"

    if not config_path.exists():
        print(f"  [skip] No config.toml found at {config_path}")
        return

    with open(config_path, "rb") as fh:
        config = tomllib.load(fh)

    # Load existing Claude settings (or start fresh)
    existing: dict = {}
    if settings_path.exists():
        try:
            with open(settings_path) as fh:
                existing = json.load(fh)
        except (json.JSONDecodeError, OSError):
            pass
    updated = dict(existing)

    changed = False

    # ── MCP servers ────────────────────────────────────────────────────────────
    mcp_servers: dict = config.get("mcp_servers", {})
    if mcp_servers:
        if "mcpServers" not in updated:
            updated["mcpServers"] = {}
        for name, cfg in mcp_servers.items():
            if name in updated["mcpServers"]:
                if verbose:
                    print(f"  [skip] MCP server '{name}' already in Claude settings")
                continue
            if "command" in cfg:
                entry = {
                    "type": "stdio",
                    "command": cfg["command"],
                    "args": cfg.get("args", []),
                    "env": cfg.get("env", {}),
                }
            else:
                url = cfg.get("url", "")
                entry = {"type": "sse", "url": url}
            updated["mcpServers"][name] = entry
            changed = True
            print(f"  [+] MCP server: {name!r}  ({cfg.get('url') or cfg.get('command', '')})")

    # ── Model (informational only) ─────────────────────────────────────────────
    codex_model: str = config.get("model", "")
    if codex_model:
        suggestion = next(
            (v for k, v in MODEL_SUGGESTIONS.items() if k.lower() in codex_model.lower()),
            None,
        )
        if suggestion:
            print(f"  [i] Codex model '{codex_model}' → suggested Claude equivalent: {suggestion}")
            print(f"      (not auto-applied; set with --model or in settings manually)")
        else:
            print(f"  [i] Codex model '{codex_model}' has no known Claude equivalent")

    # ── Personality → customInstructions ──────────────────────────────────────
    personality: str = config.get("personality", "").lower()
    if personality:
        instruction = PERSONALITY_INSTRUCTIONS.get(personality)
        if instruction:
            existing_instr: str = updated.get("customInstructions", "")
            if instruction not in existing_instr:
                updated["customInstructions"] = (
                    (existing_instr + "\n" + instruction).strip()
                )
                changed = True
                print(f"  [+] Personality '{personality}' → added to customInstructions")
            else:
                if verbose:
                    print(f"  [skip] Personality instruction already present")
        else:
            print(f"  [i] Personality '{personality}' not recognized (ignored)")

    # ── Reasoning effort (informational) ──────────────────────────────────────
    effort: str = config.get("model_reasoning_effort", "")
    if effort:
        print(f"  [i] model_reasoning_effort='{effort}' (no direct Claude equivalent)")

    # ── Write ──────────────────────────────────────────────────────────────────
    if changed:
        if not dry_run:
            settings_path.write_text(json.dumps(updated, indent=2) + "\n")
            print(f"  [ok] Settings written → {settings_path}")
        else:
            print(f"  [dry-run] Would write settings → {settings_path}")
    else:
        print(f"  [=]  Settings unchanged")


# ── Session discovery ─────────────────────────────────────────────────────────

def find_rollout_files(
    sessions_dir: Path,
    since: Optional[datetime] = None,
    project_path: Optional[str] = None,
) -> list[Path]:
    if not sessions_dir.is_dir():
        return []

    files: list[Path] = []
    for year_dir in sorted(sessions_dir.iterdir()):
        if not year_dir.is_dir():
            continue
        for month_dir in sorted(year_dir.iterdir()):
            if not month_dir.is_dir():
                continue
            for day_dir in sorted(month_dir.iterdir()):
                if not day_dir.is_dir():
                    continue
                if since:
                    try:
                        d = datetime(
                            int(year_dir.name),
                            int(month_dir.name),
                            int(day_dir.name),
                            tzinfo=timezone.utc,
                        )
                        if d < since:
                            continue
                    except ValueError:
                        pass
                files.extend(sorted(day_dir.glob("rollout-*.jsonl")))
    return files


# ── Session import ────────────────────────────────────────────────────────────

def import_sessions(
    codex_home: Path,
    claude_home: Path,
    since: Optional[datetime] = None,
    project_path: Optional[str] = None,
    limit: Optional[int] = None,
    dry_run: bool = False,
    verbose: bool = False,
    overwrite: bool = False,
) -> tuple[int, int, int]:
    """Returns (imported, skipped, failed)."""
    sessions_dir = codex_home / "sessions"
    projects_dir = claude_home / "projects"

    files = find_rollout_files(sessions_dir, since, project_path)
    if not files:
        print("  [skip] No session files found")
        return 0, 0, 0

    if limit:
        files = files[:limit]

    imported = skipped = failed = 0

    for filepath in files:
        rel = filepath.relative_to(sessions_dir)

        try:
            events = _parse_rollout_file(filepath)
        except OSError as exc:
            print(f"  [err]  {rel}: {exc}")
            failed += 1
            continue

        session_id, cwd, messages = convert_rollout(events)
        if session_id is None:
            print(f"  [skip] {rel}: {cwd}")
            skipped += 1
            continue

        # Project path filter (applied after parsing so we have the cwd)
        if project_path and cwd != project_path:
            print(f"  [skip] {session_id[:8]}…  project mismatch ({cwd})")
            skipped += 1
            continue

        project_dir_name = _encode_path(cwd) if cwd else "unknown"
        output_dir = projects_dir / project_dir_name
        output_file = output_dir / f"{session_id}.jsonl"

        if output_file.exists() and not overwrite:
            print(f"  [skip] {session_id[:8]}…  already imported (use --overwrite to replace)")
            skipped += 1
            continue

        # Compute output size from the serialised messages
        serialised = [json.dumps(msg, ensure_ascii=False) for msg in messages]
        output_bytes = sum(len(s) + 1 for s in serialised)  # +1 for newline
        size_str = (
            f"{output_bytes / 1024:.1f} KB"
            if output_bytes < 1024 * 1024
            else f"{output_bytes / (1024 * 1024):.1f} MB"
        )

        if not dry_run:
            output_dir.mkdir(parents=True, exist_ok=True)
            with open(output_file, "w", encoding="utf-8") as fh:
                for s in serialised:
                    fh.write(s + "\n")
            # Set file mtime to the session's original timestamp so Claude
            # sorts imported sessions by their real date, not today's date.
            session_ts = messages[0].get("timestamp", "")
            if session_ts:
                try:
                    dt = datetime.fromisoformat(session_ts.rstrip("Z")).replace(tzinfo=timezone.utc)
                    mtime = dt.timestamp()
                    os.utime(output_file, (mtime, mtime))
                except ValueError:
                    pass

        # Summary line
        user_msgs = [
            m for m in messages
            if m.get("type") == "user"
            and isinstance(m.get("message", {}).get("content"), str)
        ]
        snippet = (
            repr(user_msgs[0]["message"]["content"][:72]) if user_msgs else "(no user messages)"
        )
        n_user = sum(1 for m in messages if m.get("type") == "user")
        n_asst = sum(1 for m in messages if m.get("type") == "assistant")
        prefix = "dry" if dry_run else "+"
        print(f"  [{prefix}] {session_id[:8]}…  {cwd or 'unknown'}")
        print(f"        {snippet}")
        print(f"        {n_user} user + {n_asst} assistant messages  •  {size_str}")

        imported += 1

    return imported, skipped, failed


# ── List mode ─────────────────────────────────────────────────────────────────

def list_sessions(
    codex_home: Path,
    since: Optional[datetime] = None,
    project_path: Optional[str] = None,
) -> None:
    sessions_dir = codex_home / "sessions"
    files = find_rollout_files(sessions_dir, since, project_path)
    if not files:
        print("  No session files found.")
        return

    print(f"  {'DATE':<12} {'SESSION ID':<38} CWD")
    print("  " + "-" * 80)
    for f in files:
        try:
            with open(f, encoding="utf-8") as fh:
                first = fh.readline().strip()
            obj = json.loads(first)
            if obj.get("type") == "session_meta":
                p = obj["payload"]
                sid = p.get("id", "?")
                cwd = p.get("cwd", "?")
                ts = p.get("timestamp", "?")[:10]
                print(f"  {ts:<12} {sid:<38} {cwd}")
            else:
                print(f"  {'?':<12} {f.name}")
        except Exception:
            print(f"  {'?':<12} {f.name}")
    print(f"\n  Total: {len(files)} file(s)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="codex_to_claude.py",
        description="Import OpenAI Codex settings and sessions into Claude Code",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--codex-home", default=str(CODEX_HOME),
                   metavar="DIR", help="Codex home directory (default: ~/.codex)")
    p.add_argument("--claude-home", default=str(CLAUDE_HOME),
                   metavar="DIR", help="Claude home directory (default: ~/.claude)")
    p.add_argument("--dry-run", "-n", action="store_true",
                   help="Preview changes without writing any files")
    p.add_argument("--since", metavar="YYYY-MM-DD",
                   help="Only import sessions on or after this date")
    p.add_argument("--project", metavar="PATH",
                   help="Only import sessions whose cwd matches this path")
    p.add_argument("--limit", type=int, metavar="N",
                   help="Stop after importing N sessions")
    p.add_argument("--settings-only", action="store_true",
                   help="Import settings only, skip sessions")
    p.add_argument("--sessions-only", action="store_true",
                   help="Import sessions only, skip settings")
    p.add_argument("--list", action="store_true",
                   help="List available Codex sessions without importing")
    p.add_argument("--overwrite", action="store_true",
                   help="Re-import sessions that already exist in Claude")
    p.add_argument("--inspect", action="store_true",
                   help="Write output to ./inspect-output/ next to the script instead of ~/.claude")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Show more detail")
    return p


def main() -> None:
    args = _build_parser().parse_args()

    codex_home = Path(args.codex_home)
    claude_home = Path(args.claude_home)

    if not codex_home.is_dir():
        print(f"Error: Codex home not found: {codex_home}", file=sys.stderr)
        sys.exit(1)

    if args.inspect:
        import shutil
        claude_home = Path(__file__).parent / "inspect-output"
        if claude_home.exists():
            shutil.rmtree(claude_home)
        claude_home.mkdir()
        print(f"=== INSPECT MODE — writing to {claude_home} ===\n")
    elif not claude_home.is_dir():
        print(f"Error: Claude home not found: {claude_home}", file=sys.stderr)
        sys.exit(1)

    since: Optional[datetime] = None
    if args.since:
        try:
            since = datetime.strptime(args.since, "%Y-%m-%d").replace(tzinfo=timezone.utc)
        except ValueError:
            print(f"Error: invalid date '{args.since}' — use YYYY-MM-DD", file=sys.stderr)
            sys.exit(1)

    # ── List mode ──────────────────────────────────────────────────────────────
    if args.list:
        print(f"Codex sessions in {codex_home / 'sessions'}:\n")
        list_sessions(codex_home, since, args.project)
        return

    if args.dry_run:
        print("=== DRY RUN — no files will be written ===\n")

    # ── Settings ───────────────────────────────────────────────────────────────
    if not args.sessions_only:
        print("── Settings ──────────────────────────────────────────────────────────")
        import_settings(codex_home, claude_home, dry_run=args.dry_run, verbose=args.verbose)
        print()

    # ── Sessions ───────────────────────────────────────────────────────────────
    if not args.settings_only:
        print("── Sessions ──────────────────────────────────────────────────────────")
        imported, skipped, failed = import_sessions(
            codex_home,
            claude_home,
            since=since,
            project_path=args.project,
            limit=args.limit,
            dry_run=args.dry_run,
            verbose=args.verbose,
            overwrite=args.overwrite,
        )
        print()
        action = "Would import" if args.dry_run else "Imported"
        print(f"  {action}: {imported}   Skipped: {skipped}   Failed: {failed}")

    print("\nDone.")


if __name__ == "__main__":
    main()
