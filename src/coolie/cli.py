from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from .git_ops import merge_worktree_branch, remove_worktree
from .server import (
    DEFAULT_MODEL_FALLBACK,
    _execute_task,
    _prepare_task_record,
    list_qoder_models,
)


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


async def _cmd_run(args: argparse.Namespace) -> int:
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt:
        prompt = " ".join(args.prompt)
    elif not sys.stdin.isatty():
        prompt = sys.stdin.read()
    else:
        _print_json({"ok": False, "error": "No prompt provided (pass positional prompt, --prompt-file, or stdin)."})
        return 2

    prompt = prompt.strip()
    if not prompt:
        _print_json({"ok": False, "error": "Prompt is empty."})
        return 2

    record = await _prepare_task_record(
        prompt,
        args.cwd,
        use_worktree=not args.no_worktree,
        worktree_name=args.worktree_name,
        model=args.model,
    )
    await _execute_task(
        record,
        reasoning_effort=args.reasoning_effort,
        permission_mode=args.permission_mode,
        resume_session_id=args.resume,
        append_system_prompt=args.append_system_prompt,
        timeout_seconds=args.timeout,
        max_diff_chars=args.max_diff_chars,
    )
    _print_json(record.to_full_dict())
    return 0 if record.status == "completed" else 1


async def _cmd_merge(args: argparse.Namespace) -> int:
    res = await merge_worktree_branch(
        args.repo,
        args.worktree,
        args.branch,
        commit_message=args.message,
        cleanup=not args.no_cleanup,
    )
    _print_json(res)
    return 0 if res.get("ok") else 1


async def _cmd_clean(args: argparse.Namespace) -> int:
    res = await remove_worktree(
        args.repo,
        args.worktree,
        branch=args.branch,
        delete_branch=bool(args.branch),
        force=args.force,
    )
    _print_json(res)
    return 0 if res.get("ok") else 1


async def _cmd_models(_args: argparse.Namespace) -> int:
    res = await list_qoder_models()
    _print_json(res)
    return 0 if res.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coolie",
        description=(
            "Coolie (苦力) — Zero-polling CLI wrapper for qodercli with git worktree isolation. "
            f"Default model: QODER_DEFAULT_MODEL or {DEFAULT_MODEL_FALLBACK}."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # coolie run
    p_run = sub.add_parser("run", help="Run a coding/review task via qodercli and emit structured JSON + git diff.")
    p_run.add_argument("--cwd", required=True, help="Target repository or working directory.")
    p_run.add_argument("-m", "--model", default=None, help="Qoder model override (default: QODER_DEFAULT_MODEL or DeepSeek-V4-Pro).")
    p_run.add_argument("--worktree-name", default=None, help="Custom suffix for worktree dir and branch.")
    p_run.add_argument("--no-worktree", action="store_true", help="Run directly in --cwd without creating a git worktree.")
    p_run.add_argument("--reasoning-effort", default=None, help="Optional qodercli --reasoning-effort level.")
    p_run.add_argument("--permission-mode", default="bypass_permissions", help="qodercli permission mode.")
    p_run.add_argument("-r", "--resume", default=None, help="Resume a previous qodercli session_id.")
    p_run.add_argument("--append-system-prompt", default=None, help="Extra system prompt constraints.")
    p_run.add_argument("--timeout", type=int, default=900, help="Hard timeout in seconds (default: 900).")
    p_run.add_argument("--max-diff-chars", type=int, default=25000, help="Max git diff chars in output (default: 25000).")
    p_run.add_argument("-f", "--prompt-file", default=None, help="Read task prompt from a file.")
    p_run.add_argument("prompt", nargs="*", help="Task prompt (or pipe via stdin / --prompt-file).")

    # coolie merge
    p_merge = sub.add_parser("merge", help="Commit worktree changes, merge branch into main repo, and clean up.")
    p_merge.add_argument("--repo", required=True, help="Path to main git repository.")
    p_merge.add_argument("--worktree", required=True, help="Path to the task worktree.")
    p_merge.add_argument("--branch", required=True, help="Branch name created for the task.")
    p_merge.add_argument("-m", "--message", default=None, help="Commit / merge message.")
    p_merge.add_argument("--no-cleanup", action="store_true", help="Keep worktree and branch after merge.")

    # coolie clean
    p_clean = sub.add_parser("clean", help="Remove a task worktree (and optionally delete its branch).")
    p_clean.add_argument("--repo", required=True, help="Path to main git repository.")
    p_clean.add_argument("--worktree", required=True, help="Path to the task worktree.")
    p_clean.add_argument("--branch", default=None, help="Optional branch name to delete.")
    p_clean.add_argument("--force", action="store_true", help="Force removal even with uncommitted changes.")

    # coolie models
    sub.add_parser("models", help="List available Qoder CLI models.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "run": _cmd_run,
        "merge": _cmd_merge,
        "clean": _cmd_clean,
        "models": _cmd_models,
    }
    rc = asyncio.run(handlers[args.command](args))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
