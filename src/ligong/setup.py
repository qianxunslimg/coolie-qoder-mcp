from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

from .server import (
    DEFAULT_MODEL_FALLBACK,
    DEFAULT_REASONING_EFFORT_FALLBACK,
    _resolve_model,
    _resolve_qoder_bin,
    _resolve_reasoning_effort,
)

QODER_WORKER_START = "<!-- QODER_WORKER_START -->"
QODER_WORKER_END = "<!-- QODER_WORKER_END -->"

LIGONG_MCP_START = "# LIGONG_MCP_START"
LIGONG_MCP_END = "# LIGONG_MCP_END"

SUPPORTED_BRAINS = ("antigravity", "codex", "claude")

ANTIGRAVITY_GEMINI_RULE = """\
## Ligong (Qoder Worker) Auto-Delegation

- **Handle directly**: pure Q&A, quick lookups, architecture planning, root-cause debugging, and small edits (1–2 files or ≤30 lines).
- **Auto-delegate via `ligong` CLI (`Qwen4-Max` + `max` reasoning)**: new features, multi-file refactoring, tests, batch edits, and PR reviews.
- **Rules to keep Ligong fast & prevent timeouts**:
  1. **Pin exact paths in the spec**: always pass concrete target files + 1–2 reference/template files so Ligong finishes in ~15–20 turns instead of wandering the repo. Never ask Ligong to run heavy multi-minute C++/FFmpeg source builds—delegate code/recipe/test writing + fast checks only.
  2. **Parallelize upfront**: for >6 files or large PR reviews, split into 2–4 focused subtasks via ONE background `run_command` (`WaitMsBeforeAsync=500`):
     `ligong batch --cwd <repo> --tasks-file <file>`
  3. **Single focused task**: run in background via `run_command` (`WaitMsBeforeAsync=500`):
     `ligong run --cwd <repo> --worktree-name <slug> "<spec>"`
  4. **ZERO polling & ZERO timers**: NEVER use `schedule` timers or polling loops — let OS background-task completion wake you ONCE.
  5. **NEVER debug `ligong`/`qodercli`**: no `PONG` pings or log digging. On timeout with `session_id`, run `resume_hint` once to wrap up; if `turns_completed == 0`, handle directly.
  6. **Land cleanly**: review `git_diff`, then `ligong merge` (or `ligong clean --force`).
"""

ANTIGRAVITY_SKILL = """\
---
name: qoder-worker
description: Delegate heavy coding, refactoring, testing, and review work to the local qodercli worker via the zero-polling `ligong` CLI.
---

# qoder-worker

Hand off large or repetitive coding tasks to the local `qodercli` worker (`Qwen4-Max` + `max` reasoning) without burning your own context.

## When to use
- New features, multi-file refactoring, test suites, batch edits, and PR reviews.
- Any task touching >6 files or a large PR.

## How to delegate
1. Single focused task — run in the background via `run_command` with `WaitMsBeforeAsync=500`:
   `ligong run --cwd <repo> --worktree-name <slug> "<spec>"`
2. >6 files / large PR — write a tasks JSON, then run ONE `ligong batch --cwd <repo> --tasks-file <file>`.
3. Review the returned `git_diff`, then `ligong merge` (or `ligong clean --force`).

## Rules
- Handle directly: Q&A, quick lookups, planning, root-cause debugging, small edits (1–2 files / ≤30 lines).
- NEVER use `schedule` timers or poll — wait for the OS process-exit wakeup.
- NEVER debug `ligong` / `qodercli`.
"""

CODEX_AGENTS_RULE = """\
## Ligong (Qoder Worker) Auto-Delegation

- **Handle directly**: pure Q&A, quick lookups, architecture planning, root-cause debugging, and small edits (1–2 files or ≤30 lines).
- **Auto-delegate to `ligong` CLI (`Qwen4-Max` + `max` reasoning)**: new features, multi-file refactoring, tests, batch edits, and PR reviews.
- **Prevent timeouts & wasted turns**:
  - Always include **exact target files + 1–2 reference/template files** in the spec so Ligong finishes in ~15–20 turns instead of wandering the repo.
  - Keep Ligong focused on **code/recipe/test writing + fast syntax/unit checks**; do NOT delegate heavy multi-minute C++/FFmpeg source builds or large downloads to Ligong.
- **Parallelize** >6 files or large PRs upfront via ONE `ligong batch --cwd <repo> --tasks-file <file>` call (use a generous shell timeout ≥900s).
- **Single focused task**: `ligong run --cwd <repo> --worktree-name <slug> "<spec>"`.
- **MCP fallback**: if the shell sandbox blocks network/worktree access and `ligong` MCP tools are available, fall back to `dispatch_to_qoder` / `run_qoder_batch` / `wait_qoder_task` / `merge_qoder_worktree`.
- **Never waste turns debugging** `ligong` / `qodercli` (`PONG` probes or logs); on timeout use `resume_hint` once if `session_id` is present, or handle directly if `turns_completed == 0`.
"""

CODEX_SKILL = """\
---
name: qoder-worker
description: Delegate heavy coding, refactoring, testing, and review work to the local qodercli worker via the zero-polling `ligong` CLI.
---

# qoder-worker

Hand off large or repetitive coding tasks to the local `qodercli` worker (`Qwen4-Max` + `max` reasoning) without burning your own context.

## When to use
- New features, multi-file refactoring, test suites, batch edits, and PR reviews.
- Any task touching >6 files or a large PR.

## How to delegate
1. Single focused task:
   `ligong run --cwd <repo> --worktree-name <slug> "<spec>"`
2. >6 files / large PR — write a tasks JSON, then run ONE:
   `ligong batch --cwd <repo> --tasks-file <file>` (shell timeout ≥600s)
3. Review the returned `git_diff`, then `ligong merge` (or `ligong clean --force`).

## MCP fallback
If the shell sandbox blocks network/worktree access and `ligong` MCP tools are available, use `dispatch_to_qoder` / `run_qoder_batch` / `wait_qoder_task` / `merge_qoder_worktree`.

## Rules
- Handle directly: Q&A, quick lookups, planning, root-cause debugging, small edits (1–2 files / ≤30 lines).
- NEVER debug `ligong` / `qodercli` (`PONG` probes or logs); on timeout use `resume_hint` once if `session_id` is present, or handle directly if `turns_completed == 0`.
"""

CLAUDE_RULE = """\
## Ligong (Qoder Worker) Delegation

- **Handle directly**: pure Q&A, quick lookups, architecture planning, root-cause debugging, and small edits (1–2 files or ≤30 lines).
- **Delegate to `ligong` CLI (`Qwen4-Max` + `max` reasoning)**: new features, multi-file refactoring, tests, batch edits, and PR reviews.
- **Parallelize** >6 files or large PRs upfront via ONE `ligong batch --cwd <repo> --tasks-file <file>` (generous shell timeout ≥600s).
- **Single focused task**: `ligong run --cwd <repo> --worktree-name <slug> "<spec>"`.
- **MCP fallback**: if the shell sandbox blocks worktree/network access and `ligong` MCP tools are available, use `dispatch_to_qoder` / `run_qoder_batch` / `wait_qoder_task` / `merge_qoder_worktree`.
- Review the returned `git_diff`, then `ligong merge` (or `ligong clean --force`).
"""


def _extract_delimited(text: str, start_marker: str, end_marker: str) -> str:
    start_idx = text.find(start_marker)
    end_idx = text.find(end_marker)
    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
        return ""
    line_end = text.find("\n", end_idx)
    if line_end == -1:
        line_end = len(text)
    else:
        line_end += 1
    return text[start_idx:line_end]


def _upsert_delimited_block(
    path: Path, block: str, start_marker: str, end_marker: str, dry_run: bool
) -> dict[str, Any]:
    path = Path(path)
    existing = path.read_text(encoding="utf-8") if path.exists() else ""

    marked = f"{start_marker}\n{block.rstrip()}\n{end_marker}\n"
    start_idx = existing.find(start_marker)
    end_idx = existing.find(end_marker)

    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        line_end = existing.find("\n", end_idx)
        if line_end == -1:
            line_end = len(existing)
        else:
            line_end += 1
        new_content = existing[:start_idx] + marked + existing[line_end:]
        action = "replaced"
    else:
        new_content = existing
        if new_content and not new_content.endswith("\n"):
            new_content += "\n"
        new_content += marked
        action = "inserted"

    if new_content == existing:
        action = "unchanged"

    result: dict[str, Any] = {
        "path": str(path),
        "action": action,
        "written": False,
        "dry_run": dry_run,
    }
    if action != "unchanged" and not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(new_content, encoding="utf-8")
        result["written"] = True
    return result


def upsert_marked_block(path: Path, block: str, dry_run: bool = False) -> dict[str, Any]:
    """Insert or replace the `<!-- QODER_WORKER_START/END -->` block in a markdown file."""
    return _upsert_delimited_block(path, block, QODER_WORKER_START, QODER_WORKER_END, dry_run)


def _write_skill(path: Path, content: str, dry_run: bool) -> dict[str, Any]:
    path = Path(path)
    exists = path.exists()
    unchanged = exists and path.read_text(encoding="utf-8") == content
    if unchanged:
        action = "unchanged"
    else:
        action = "replaced" if exists else "inserted"
    result: dict[str, Any] = {
        "path": str(path),
        "action": action,
        "written": False,
        "dry_run": dry_run,
    }
    if not unchanged and not dry_run:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        result["written"] = True
    return result


def upsert_codex_mcp_toml(
    config_path: Path,
    ligong_mcp_bin: str,
    qoder_bin: str,
    default_model: str,
    default_effort: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotently add/update the ligong MCP server block in a Codex config.toml."""
    config_path = Path(config_path)
    existing = config_path.read_text(encoding="utf-8") if config_path.exists() else ""

    managed = _extract_delimited(existing, LIGONG_MCP_START, LIGONG_MCP_END)
    outside = existing.replace(managed, "", 1) if managed else existing
    if re.search(r"^\s*\[mcp_servers\.ligong\]\s*$", outside, re.MULTILINE):
        return {
            "path": str(config_path),
            "action": "skipped",
            "written": False,
            "dry_run": dry_run,
            "reason": "[mcp_servers.ligong] already defined outside the managed block",
        }

    block = (
        "[mcp_servers.ligong]\n"
        f'command = "{ligong_mcp_bin}"\n'
        "\n"
        "[mcp_servers.ligong.env]\n"
        f'QODERCLI_BIN = "{qoder_bin}"\n'
        f'QODER_DEFAULT_MODEL = "{default_model}"\n'
        f'QODER_DEFAULT_REASONING_EFFORT = "{default_effort}"\n'
    )
    return _upsert_delimited_block(config_path, block, LIGONG_MCP_START, LIGONG_MCP_END, dry_run)


def _resolve_ligong_mcp_bin() -> str:
    found = shutil.which("ligong-mcp")
    if found:
        return found
    ligong = shutil.which("ligong")
    if ligong:
        for base in (Path(ligong).resolve().parent, Path(ligong).parent):
            sibling = base / "ligong-mcp"
            if sibling.exists():
                return str(sibling)
    return "ligong-mcp"


def setup_brain(
    brain: str,
    *,
    with_mcp: bool = False,
    dry_run: bool = False,
    home_dir: Path | None = None,
) -> dict[str, Any]:
    brain = (brain or "").strip().lower()
    if brain not in SUPPORTED_BRAINS:
        raise ValueError(
            f"Unsupported brain {brain!r}; expected one of {', '.join(SUPPORTED_BRAINS)}"
        )

    home = Path(home_dir).expanduser() if home_dir is not None else Path.home()

    qoder_bin = _resolve_qoder_bin()
    ligong_mcp_bin = _resolve_ligong_mcp_bin()
    default_model = _resolve_model(None) or DEFAULT_MODEL_FALLBACK
    default_effort = _resolve_reasoning_effort(None) or DEFAULT_REASONING_EFFORT_FALLBACK

    files: list[dict[str, Any]] = []

    if brain == "antigravity":
        files.append(
            upsert_marked_block(
                home / ".gemini" / "GEMINI.md", ANTIGRAVITY_GEMINI_RULE, dry_run=dry_run
            )
        )
        files.append(
            _write_skill(
                home / ".gemini" / "config" / "skills" / "qoder-worker" / "SKILL.md",
                ANTIGRAVITY_SKILL,
                dry_run,
            )
        )
    elif brain == "codex":
        files.append(
            upsert_marked_block(home / ".codex" / "AGENTS.md", CODEX_AGENTS_RULE, dry_run=dry_run)
        )
        files.append(
            _write_skill(
                home / ".codex" / "skills" / "qoder-worker" / "SKILL.md",
                CODEX_SKILL,
                dry_run,
            )
        )
        if with_mcp:
            files.append(
                upsert_codex_mcp_toml(
                    home / ".codex" / "config.toml",
                    ligong_mcp_bin,
                    qoder_bin,
                    default_model,
                    default_effort,
                    dry_run=dry_run,
                )
            )
    elif brain == "claude":
        files.append(
            upsert_marked_block(home / ".claude" / "CLAUDE.md", CLAUDE_RULE, dry_run=dry_run)
        )

    return {
        "ok": True,
        "brain": brain,
        "with_mcp": with_mcp,
        "dry_run": dry_run,
        "home_dir": str(home),
        "files": files,
    }
