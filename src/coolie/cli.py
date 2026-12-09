from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

from .git_ops import merge_worktree_branch, remove_worktree, run_simple_cmd
from .server import (
    DEFAULT_MODEL_FALLBACK,
    DEFAULT_REASONING_EFFORT_FALLBACK,
    _execute_task,
    _prepare_task_record,
    _resolve_model,
    _resolve_qoder_bin,
    _resolve_reasoning_effort,
    list_qoder_models,
)
from .setup import setup_brain
from .stats import (
    format_stats_report,
    load_stats,
    summarize_brain_transcripts,
    summarize_codex_sessions,
    summarize_coolie_stats,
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
        strict_mcp_config=not args.allow_external_mcp,
    )
    _print_json(record.to_full_dict())
    return 0 if record.status == "completed" else 1


async def _run_one_batch_item(
    item: dict[str, Any], default_cwd: str, args: argparse.Namespace, sem: asyncio.Semaphore
) -> dict[str, Any]:
    async with sem:
        name = str(item.get("name") or item.get("worktree_name") or "part")
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            return {"name": name, "status": "failed", "error": "Empty prompt in batch item"}
        cwd = str(item.get("cwd") or default_cwd)
        use_wt = bool(item.get("use_worktree", not args.no_worktree))
        wt_name = item.get("worktree_name") or (name if use_wt else None)
        model = item.get("model", args.model)
        effort = item.get("reasoning_effort", args.reasoning_effort)
        timeout = int(item.get("timeout", args.timeout))
        max_diff = int(item.get("max_diff_chars", args.max_diff_chars))

        record = await _prepare_task_record(
            prompt,
            cwd,
            use_worktree=use_wt,
            worktree_name=wt_name,
            model=model,
        )
        await _execute_task(
            record,
            reasoning_effort=effort,
            permission_mode=str(item.get("permission_mode", args.permission_mode)),
            resume_session_id=item.get("resume"),
            append_system_prompt=item.get("append_system_prompt", args.append_system_prompt),
            timeout_seconds=timeout,
            max_diff_chars=max_diff,
            strict_mcp_config=not args.allow_external_mcp,
        )
        out = record.to_full_dict()
        out["name"] = name
        return out


async def _cmd_batch(args: argparse.Namespace) -> int:
    raw = Path(args.tasks_file).read_text(encoding="utf-8")
    spec = json.loads(raw)
    items = spec.get("tasks") if isinstance(spec, dict) else spec
    if not isinstance(items, list) or not items:
        _print_json({"ok": False, "error": "tasks-file must be a non-empty JSON array or {'tasks': [...]}"})
        return 2

    started = time.time()
    sem = asyncio.Semaphore(max(1, args.concurrency))
    results = await asyncio.gather(
        *[_run_one_batch_item(item, args.cwd, args, sem) for item in items],
        return_exceptions=True,
    )

    formatted: list[dict[str, Any]] = []
    all_ok = True
    for idx, res in enumerate(results):
        if isinstance(res, Exception):
            all_ok = False
            formatted.append({"name": items[idx].get("name", f"task-{idx}"), "status": "failed", "error": str(res)})
        else:
            if res.get("status") != "completed":
                all_ok = False
            formatted.append(res)

    _print_json(
        {
            "ok": all_ok,
            "total": len(formatted),
            "completed": sum(1 for r in formatted if r.get("status") == "completed"),
            "duration_seconds": round(time.time() - started, 2),
            "results": formatted,
        }
    )
    return 0 if all_ok else 1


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


async def _cmd_doctor(_args: argparse.Namespace) -> int:
    qbin = _resolve_qoder_bin()
    rc, ver_out, ver_err = await run_simple_cmd([qbin, "--version"], timeout=10.0)
    _print_json(
        {
            "ok": rc == 0,
            "qodercli_bin": qbin,
            "qodercli_version": ver_out.strip() or None,
            "default_model": _resolve_model(None),
            "default_reasoning_effort": _resolve_reasoning_effort(None),
            "error": ver_err.strip() if rc != 0 else None,
        }
    )
    return 0 if rc == 0 else 1


async def _cmd_stats(args: argparse.Namespace) -> int:
    stats_file = Path(args.stats_file) if args.stats_file else None
    entries = load_stats(days=args.days, stats_file=stats_file)
    coolie_summary = summarize_coolie_stats(entries)

    brain = args.brain
    if getattr(args, "no_brain", False):
        brain = "none"

    brain_summary = None
    codex_summary = None
    if brain in ("all", "antigravity"):
        brain_summary = summarize_brain_transcripts(days=args.days)
    if brain in ("all", "codex"):
        codex_summary = summarize_codex_sessions(days=args.days)

    if args.json:
        data: dict[str, Any] = {"coolie": coolie_summary}
        if brain_summary is not None:
            data["brain"] = brain_summary
        if codex_summary is not None:
            data["codex"] = codex_summary
        _print_json(data)
    else:
        print(format_stats_report(coolie_summary, brain_summary, codex_summary))
    return 0


async def _cmd_setup(args: argparse.Namespace) -> int:
    try:
        result = setup_brain(args.brain, with_mcp=args.with_mcp, dry_run=args.dry_run)
    except ValueError as exc:
        _print_json({"ok": False, "error": str(exc)})
        return 2
    _print_json(result)
    return 0 if result.get("ok") else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coolie",
        description=(
            "Coolie (苦力) — Zero-polling, stream-tracked CLI wrapper for qodercli with git worktree isolation. "
            f"Defaults: model={DEFAULT_MODEL_FALLBACK}, reasoning_effort={DEFAULT_REASONING_EFFORT_FALLBACK}."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common_exec_flags(p: argparse.ArgumentParser) -> None:
        p.add_argument("--cwd", required=True, help="Target repository or working directory.")
        p.add_argument("-m", "--model", default=None, help=f"Qoder model override (default: {DEFAULT_MODEL_FALLBACK}).")
        p.add_argument("--no-worktree", action="store_true", help="Run directly in --cwd without creating a git worktree.")
        p.add_argument("--reasoning-effort", default=None, help=f"Reasoning effort (default: {DEFAULT_REASONING_EFFORT_FALLBACK}).")
        p.add_argument("--permission-mode", default="bypass_permissions", help="qodercli permission mode.")
        p.add_argument("--append-system-prompt", default=None, help="Extra system prompt constraints.")
        p.add_argument("--allow-external-mcp", action="store_true", help="Do not pass --strict-mcp-config (slower startup).")
        p.add_argument("--timeout", type=int, default=600, help="Hard timeout in seconds per task (default: 600).")
        p.add_argument("--max-diff-chars", type=int, default=25000, help="Max git diff chars in output (default: 25000).")

    # coolie run
    p_run = sub.add_parser("run", help="Run one task via qodercli and emit structured JSON + git diff.")
    add_common_exec_flags(p_run)
    p_run.add_argument("--worktree-name", default=None, help="Custom suffix for worktree dir and branch.")
    p_run.add_argument("-r", "--resume", default=None, help="Resume a previous qodercli session_id.")
    p_run.add_argument("-f", "--prompt-file", default=None, help="Read task prompt from a file.")
    p_run.add_argument("prompt", nargs="*", help="Task prompt (or pipe via stdin / --prompt-file).")

    # coolie batch
    p_batch = sub.add_parser(
        "batch",
        help="Run multiple subtasks in parallel inside one process (1 single wakeup when all finish).",
    )
    add_common_exec_flags(p_batch)
    p_batch.add_argument("--tasks-file", required=True, help="JSON file containing a list of {name, prompt, ...} tasks.")
    p_batch.add_argument("--concurrency", type=int, default=4, help="Max parallel qodercli workers (default: 4).")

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

    # coolie models / doctor
    sub.add_parser("models", help="List available Qoder CLI models.")
    sub.add_parser("doctor", help="Quick health check for qodercli and coolie defaults.")

    # coolie setup
    p_setup = sub.add_parser(
        "setup",
        help="Install/refresh the Coolie worker rules for a Brain (antigravity/codex/claude).",
    )
    p_setup.add_argument("brain", choices=["antigravity", "codex", "claude"], help="Target brain to configure.")
    p_setup.add_argument("--with-mcp", action="store_true", help="Also configure the coolie MCP server (codex).")
    p_setup.add_argument("--dry-run", action="store_true", help="Preview changes without writing any files.")

    # coolie stats
    p_stats = sub.add_parser(
        "stats",
        help="Show token & workload telemetry for coolie tasks and Brain transcripts.",
    )
    p_stats.add_argument("--days", type=int, default=None, help="Only include entries from the last N days.")
    p_stats.add_argument("--json", action="store_true", help="Emit JSON instead of a human-readable report.")
    p_stats.add_argument("--brain", choices=["all", "antigravity", "codex", "none"], default="all", help="Which brain(s) to include (default: all).")
    p_stats.add_argument("--no-brain", action="store_true", help="Skip Brain transcript comparison (alias for --brain none).")
    p_stats.add_argument("--stats-file", default=None, help="Override the stats ledger JSONL file.")

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = {
        "run": _cmd_run,
        "batch": _cmd_batch,
        "merge": _cmd_merge,
        "clean": _cmd_clean,
        "models": _cmd_models,
        "doctor": _cmd_doctor,
        "stats": _cmd_stats,
        "setup": _cmd_setup,
    }
    rc = asyncio.run(handlers[args.command](args))
    raise SystemExit(rc)


if __name__ == "__main__":
    main()
