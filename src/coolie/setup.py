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

COOLIE_MCP_START = "# COOLIE_MCP_START"
COOLIE_MCP_END = "# COOLIE_MCP_END"

SUPPORTED_BRAINS = ("antigravity", "codex", "claude")

ANTIGRAVITY_GEMINI_RULE = """\
## Coolie (Qoder Worker) Auto-Delegation

- **Handle directly**: pure Q&A, quick lookups, architecture planning, root-cause debugging, and small edits (1–2 files or ≤30 lines).
- **Auto-delegate via `coolie` CLI (`DeepSeek-V4-Pro` + `high` reasoning)**: new features, multi-file refactoring, tests, batch edits, and PR reviews.
- **Rules to keep Coolie fast & prevent timeouts**:
  1. **Pin exact paths in the spec**: always pass concrete target files + 1–2 reference/template files so Coolie finishes in ~15–20 turns instead of wandering the repo. Never ask Coolie to run heavy multi-minute C++/FFmpeg source builds—delegate code/recipe/test writing + fast checks only.
  2. **Parallelize upfront**: for >6 files or large PR reviews, split into 2–4 focused subtasks via ONE background `run_command` (`WaitMsBeforeAsync=500`):
     `coolie batch --cwd <repo> --tasks-file <file>`
  3. **Single focused task**: run in background via `run_command` (`WaitMsBeforeAsync=500`):
     `coolie run --cwd <repo> --worktree-name <slug> "<spec>"`
  4. **ZERO polling & ZERO timers**: NEVER use `schedule` timers or polling loops — let OS background-task completion wake you ONCE.
  5. **NEVER debug `coolie`/`qodercli`**: no `PONG` pings or log digging. On timeout with `session_id`, run `resume_hint` once to wrap up; if `turns_completed == 0`, handle directly.
  6. **Land cleanly**: review `git_diff`, then `coolie merge` (or `coolie clean --force`).
"""

ANTIGRAVITY_SKILL = """\
---
name: qoder-worker
description: Delegate heavy coding, refactoring, testing, and review work to the local qodercli worker via the zero-polling `coolie` CLI.
---

# qoder-worker

Hand off large or repetitive coding tasks to the local `qodercli` worker (`DeepSeek-V4-Pro` + `high` reasoning) without burning your own context.

## When to use
- New features, multi-file refactoring, test suites, batch edits, and PR reviews.
- Any task touching >6 files or a large PR.

## How to delegate
1. Single focused task — run in the background via `run_command` with `WaitMsBeforeAsync=500`:
   `coolie run --cwd <repo> --worktree-name <slug> "<spec>"`
2. >6 files / large PR — write a tasks JSON, then run ONE `coolie batch --cwd <repo> --tasks-file <file>`.
3. Review the returned `git_diff`, then `coolie merge` (or `coolie clean --force`).

## Rules
- Handle directly: Q&A, quick lookups, planning, root-cause debugging, small edits (1–2 files / ≤30 lines).
- NEVER use `schedule` timers or poll — wait for the OS process-exit wakeup.
- NEVER debug `coolie` / `qodercli`.
"""

CODEX_AGENTS_RULE = """\
## Coolie (Qoder Worker) Auto-Delegation

- **Handle directly**: pure Q&A, quick lookups, architecture planning, root-cause debugging, and small edits (1–2 files or ≤30 lines).
- **Auto-delegate to `coolie` CLI (`DeepSeek-V4-Pro` + `high` reasoning)**: new features, multi-file refactoring, tests, batch edits, and PR reviews.
- **Prevent timeouts & wasted turns**:
  - Always include **exact target files + 1–2 reference/template files** in the spec so Coolie finishes in ~15–20 turns instead of wandering the repo.
  - Keep Coolie focused on **code/recipe/test writing + fast syntax/unit checks**; do NOT delegate heavy multi-minute C++/FFmpeg source builds or large downloads to Coolie.
- **Parallelize** >6 files or large PRs upfront via ONE `coolie batch --cwd <repo> --tasks-file <file>` call (use a generous shell timeout ≥900s).
- **Single focused task**: `coolie run --cwd <repo> --worktree-name <slug> "<spec>"`.
- **MCP fallback**: if the shell sandbox blocks network/worktree access and `coolie` MCP tools are available, fall back to `dispatch_to_qoder` / `run_qoder_batch` / `wait_qoder_task` / `merge_qoder_worktree`.
- **Never waste turns debugging** `coolie` / `qodercli` (`PONG` probes or logs); on timeout use `resume_hint` once if `session_id` is present, or handle directly if `turns_completed == 0`.
"""

CODEX_SKILL = """\
---
name: qoder-worker
description: Delegate heavy coding, refactoring, testing, and review work to the local qodercli worker via the zero-polling `coolie` CLI.
---

# qoder-worker

Hand off large or repetitive coding tasks to the local `qodercli` worker (`DeepSeek-V4-Pro` + `high` reasoning) without burning your own context.

## When to use
- New features, multi-file refactoring, test suites, batch edits, and PR reviews.
- Any task touching >6 files or a large PR.

## How to delegate
1. Single focused task:
   `coolie run --cwd <repo> --worktree-name <slug> "<spec>"`
2. >6 files / large PR — write a tasks JSON, then run ONE:
   `coolie batch --cwd <repo> --tasks-file <file>` (shell timeout ≥600s)
3. Review the returned `git_diff`, then `coolie merge` (or `coolie clean --force`).

## MCP fallback
If the shell sandbox blocks network/worktree access and `coolie` MCP tools are available, use `dispatch_to_qoder` / `run_qoder_batch` / `wait_qoder_task` / `merge_qoder_worktree`.

## Rules
- Handle directly: Q&A, quick lookups, planning, root-cause debugging, small edits (1–2 files / ≤30 lines).
- NEVER debug `coolie` / `qodercli` (`PONG` probes or logs); on timeout use `resume_hint` once if `session_id` is present, or handle directly if `turns_completed == 0`.
"""

CLAUDE_RULE = """\
## Coolie (Qoder Worker) Delegation

- **Handle directly**: pure Q&A, quick lookups, architecture planning, root-cause debugging, and small edits (1–2 files or ≤30 lines).
- **Delegate to `coolie` CLI (`DeepSeek-V4-Pro` + `high` reasoning)**: new features, multi-file refactoring, tests, batch edits, and PR reviews.
- **Parallelize** >6 files or large PRs upfront via ONE `coolie batch --cwd <repo> --tasks-file <file>` (generous shell timeout ≥600s).
- **Single focused task**: `coolie run --cwd <repo> --worktree-name <slug> "<spec>"`.
- **MCP fallback**: if the shell sandbox blocks worktree/network access and `coolie` MCP tools are available, use `dispatch_to_qoder` / `run_qoder_batch` / `wait_qoder_task` / `merge_qoder_worktree`.
- Review the returned `git_diff`, then `coolie merge` (or `coolie clean --force`).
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
    coolie_mcp_bin: str,
    qoder_bin: str,
    default_model: str,
    default_effort: str,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Idempotently add/update the coolie MCP server block in a Codex config.toml."""
    config_path = Path(config_path)
    existing = config_path.read_text(encoding="utf-8") if config_path.exists() else ""

    managed = _extract_delimited(existing, COOLIE_MCP_START, COOLIE_MCP_END)
    outside = existing.replace(managed, "", 1) if managed else existing
    if re.search(r"^\s*\[mcp_servers\.coolie\]\s*$", outside, re.MULTILINE):
        return {
            "path": str(config_path),
            "action": "skipped",
            "written": False,
            "dry_run": dry_run,
            "reason": "[mcp_servers.coolie] already defined outside the managed block",
        }

    block = (
        "[mcp_servers.coolie]\n"
        f'command = "{coolie_mcp_bin}"\n'
        "\n"
        "[mcp_servers.coolie.env]\n"
        f'QODERCLI_BIN = "{qoder_bin}"\n'
        f'QODER_DEFAULT_MODEL = "{default_model}"\n'
        f'QODER_DEFAULT_REASONING_EFFORT = "{default_effort}"\n'
    )
    return _upsert_delimited_block(config_path, block, COOLIE_MCP_START, COOLIE_MCP_END, dry_run)


def _resolve_coolie_mcp_bin() -> str:
    found = shutil.which("coolie-mcp")
    if found:
        return found
    coolie = shutil.which("coolie")
    if coolie:
        for base in (Path(coolie).resolve().parent, Path(coolie).parent):
            sibling = base / "coolie-mcp"
            if sibling.exists():
                return str(sibling)
    return "coolie-mcp"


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
    coolie_mcp_bin = _resolve_coolie_mcp_bin()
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
                    coolie_mcp_bin,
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
