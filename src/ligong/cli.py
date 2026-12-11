from __future__ import annotations

import argparse
import asyncio
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from .git_ops import merge_worktree_branch, remove_worktree, run_simple_cmd
from .jobs import (
    atomic_write_json,
    format_event_line,
    get_job_dir,
    inspect_job,
    is_pid_alive,
    list_jobs,
    read_job_events,
    read_job_meta,
    read_job_result,
    stop_job,
)
from .server import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_MAX_RUNTIME_SECONDS,
    DEFAULT_MODEL_FALLBACK,
    DEFAULT_REASONING_EFFORT_FALLBACK,
    _execute_task,
    _prepare_task_record,
    _resolve_idle_timeout,
    _resolve_max_runtime,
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
    summarize_ligong_stats,
)


def _print_json(data: Any) -> None:
    print(json.dumps(data, ensure_ascii=False, indent=2))


def _is_quiet(args: argparse.Namespace) -> bool:
    if getattr(args, "quiet", False):
        return True
    return os.environ.get("LIGONG_QUIET", "").strip().lower() in ("1", "true", "yes")


def _stderr_event_printer(event: dict[str, Any]) -> None:
    print(format_event_line(event), file=sys.stderr, flush=True)


def _read_prompt_from_args(args: argparse.Namespace) -> tuple[str | None, str | None]:
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    elif args.prompt:
        prompt = " ".join(args.prompt)
    elif not sys.stdin.isatty():
        prompt = sys.stdin.read()
    else:
        return None, "No prompt provided (pass positional prompt, --prompt-file, or stdin)."

    prompt = prompt.strip()
    if not prompt:
        return None, "Prompt is empty."
    return prompt, None


async def _cmd_run(args: argparse.Namespace) -> int:
    prompt, err = _read_prompt_from_args(args)
    if err or prompt is None:
        _print_json({"ok": False, "error": err or "Prompt is empty."})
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
        idle_timeout_seconds=args.idle_timeout,
        max_diff_chars=args.max_diff_chars,
        strict_mcp_config=not args.allow_external_mcp,
        label=args.worktree_name or record.task_id,
        on_event=None if _is_quiet(args) else _stderr_event_printer,
    )
    _print_json(record.to_full_dict())
    return 0 if record.status == "completed" else 1


async def _cmd_start(args: argparse.Namespace) -> int:
    prompt, err = _read_prompt_from_args(args)
    if err or prompt is None:
        _print_json({"ok": False, "error": err or "Prompt is empty."})
        return 2

    cwd_path = Path(args.cwd).expanduser().resolve()
    if not cwd_path.is_dir():
        _print_json({"ok": False, "error": f"Working directory does not exist: {cwd_path}"})
        return 2

    task_id = f"q-{uuid.uuid4().hex[:8]}"
    job_dir = get_job_dir(task_id)
    job_dir.mkdir(parents=True, exist_ok=True)

    effective_model = _resolve_model(args.model)
    effective_effort = _resolve_reasoning_effort(args.reasoning_effort)
    effective_idle = _resolve_idle_timeout(args.idle_timeout)
    effective_max = _resolve_max_runtime(args.timeout)

    request_payload = {
        "task_id": task_id,
        "prompt": prompt,
        "cwd": str(cwd_path),
        "use_worktree": not args.no_worktree,
        "worktree_name": args.worktree_name,
        "model": effective_model,
        "reasoning_effort": effective_effort,
        "permission_mode": args.permission_mode,
        "resume_session_id": args.resume,
        "append_system_prompt": args.append_system_prompt,
        "timeout_seconds": effective_max,
        "idle_timeout_seconds": effective_idle,
        "max_diff_chars": args.max_diff_chars,
        "strict_mcp_config": not args.allow_external_mcp,
    }
    atomic_write_json(job_dir / "request.json", request_payload)

    now = time.time()
    meta_payload = {
        "task_id": task_id,
        "status": "running",
        "model": effective_model,
        "reasoning_effort": effective_effort,
        "repo_dir": str(cwd_path),
        "exec_cwd": str(cwd_path),
        "started_at": now,
        "last_event_ts": now,
        "turns_completed": 0,
        "last_activity": "starting detached worker",
        "idle_timeout_seconds": effective_idle,
        "max_runtime_seconds": effective_max,
        "job_dir": str(job_dir),
        "progress_file": str(job_dir / "progress.md"),
        "result_file": str(job_dir / "result.json"),
    }
    atomic_write_json(job_dir / "meta.json", meta_payload)

    worker_log = job_dir / "worker.log"
    with worker_log.open("ab") as log_fh:
        proc = subprocess.Popen(
            [sys.executable, "-m", "ligong.cli", "_worker", "--job-dir", str(job_dir)],
            stdin=subprocess.DEVNULL,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )

    meta_payload["worker_pid"] = proc.pid
    meta_payload["pid"] = proc.pid
    atomic_write_json(job_dir / "meta.json", meta_payload)

    _print_json(
        {
            "ok": True,
            "task_id": task_id,
            "status": "running",
            "worker_pid": proc.pid,
            "model": effective_model,
            "reasoning_effort": effective_effort,
            "idle_timeout_seconds": effective_idle,
            "max_runtime_seconds": effective_max,
            "job_dir": str(job_dir),
            "progress_file": str(job_dir / "progress.md"),
            "result_file": str(job_dir / "result.json"),
            "next_action": f"Run `ligong wait {task_id}` (or `ligong status {task_id}` for live progress).",
        }
    )
    return 0


async def _cmd_worker(args: argparse.Namespace) -> int:
    job_dir = Path(args.job_dir).expanduser().resolve()
    req = json.loads((job_dir / "request.json").read_text(encoding="utf-8"))
    task_id = str(req["task_id"])

    record = None
    try:
        record = await _prepare_task_record(
            req["prompt"],
            req["cwd"],
            use_worktree=bool(req.get("use_worktree", True)),
            worktree_name=req.get("worktree_name"),
            model=req.get("model"),
            task_id=task_id,
        )
        record.job_dir = str(job_dir)
        record.progress_file = str(job_dir / "progress.md")
        record.result_file = str(job_dir / "result.json")

        loop = asyncio.get_running_loop()
        exec_task = asyncio.create_task(
            _execute_task(
                record,
                reasoning_effort=req.get("reasoning_effort"),
                permission_mode=str(req.get("permission_mode", "bypass_permissions")),
                resume_session_id=req.get("resume_session_id"),
                append_system_prompt=req.get("append_system_prompt"),
                timeout_seconds=req.get("timeout_seconds"),
                idle_timeout_seconds=req.get("idle_timeout_seconds"),
                max_diff_chars=int(req.get("max_diff_chars", 25000)),
                strict_mcp_config=bool(req.get("strict_mcp_config", True)),
                label=req.get("worktree_name") or task_id,
            )
        )

        def _handle_stop() -> None:
            if not exec_task.done():
                exec_task.cancel()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _handle_stop)
            except (NotImplementedError, RuntimeError):
                pass

        try:
            await exec_task
        except asyncio.CancelledError:
            pass
        return 0 if record.status == "completed" else 1
    except Exception as exc:  # noqa: BLE001 - ensure detached worker always writes result.json
        err_result = {
            "task_id": task_id,
            "status": "failed",
            "error": str(exc),
            "job_dir": str(job_dir),
            "progress_file": str(job_dir / "progress.md"),
            "result_file": str(job_dir / "result.json"),
        }
        try:
            atomic_write_json(job_dir / "result.json", err_result)
        except OSError:
            pass
        return 1


async def _cmd_status(args: argparse.Namespace) -> int:
    info = inspect_job(args.task_id)
    _print_json(info)
    return 0 if info.get("ok") else 1


async def _cmd_wait(args: argparse.Namespace) -> int:
    task_id = args.task_id
    wait_seconds = max(0, int(args.wait_seconds))
    poll_interval = max(0.1, float(args.poll_interval))
    quiet = _is_quiet(args)
    events_path = get_job_dir(task_id) / "events.jsonl"
    events_offset = 0
    start = time.monotonic()

    def _drain_events() -> None:
        nonlocal events_offset
        if quiet:
            return
        evs, events_offset = read_job_events(events_path, events_offset)
        for ev in evs:
            _stderr_event_printer(ev)

    while True:
        _drain_events()
        result = read_job_result(task_id)
        if result is not None:
            _drain_events()
            _print_json(result)
            return 0 if result.get("status") == "completed" else 1

        meta = read_job_meta(task_id)
        if meta is None:
            _print_json({"ok": False, "error": f"Unknown job task_id: {task_id}"})
            return 2

        pid = meta.get("worker_pid") or meta.get("pid")
        if pid and not is_pid_alive(pid):
            _drain_events()
            # Re-check result.json once in case worker finished just before exiting
            result = read_job_result(task_id)
            if result is not None:
                _print_json(result)
                return 0 if result.get("status") == "completed" else 1
            info = inspect_job(task_id)
            _print_json(info)
            return 1

        if wait_seconds > 0 and (time.monotonic() - start) >= wait_seconds:
            info = inspect_job(task_id)
            _print_json(info)
            return 0

        await asyncio.sleep(poll_interval)


async def _cmd_watch(args: argparse.Namespace) -> int:
    poll_interval = max(0.1, float(args.poll_interval))
    follow = not bool(args.no_follow)

    if args.task_id:
        meta = read_job_meta(args.task_id)
        result = read_job_result(args.task_id)
        if meta is None and result is None:
            print(f"Unknown job task_id: {args.task_id}", file=sys.stderr)
            return 2
        watched_ids = [args.task_id]
        discover_new = False
    else:
        recent = list_jobs(limit=30)
        running_ids = [j["task_id"] for j in recent if j.get("status") == "running"]
        if running_ids:
            watched_ids = running_ids
            discover_new = True
        elif recent:
            watched_ids = [recent[0]["task_id"]]
            discover_new = False
        else:
            print("No ligong runs found yet.", file=sys.stderr)
            return 0

    offsets: dict[str, int] = {tid: 0 for tid in watched_ids}
    finished: set[str] = set()
    printed_any = False

    def _job_done(tid: str) -> bool:
        if read_job_result(tid) is not None:
            return True
        meta = read_job_meta(tid)
        if meta is None:
            return True
        pid = meta.get("worker_pid") or meta.get("pid")
        return bool(pid and not is_pid_alive(pid))

    try:
        while True:
            if discover_new:
                for job in list_jobs(limit=30):
                    tid = job.get("task_id")
                    if tid and job.get("status") == "running" and tid not in offsets:
                        offsets[tid] = 0
                        watched_ids.append(tid)

            for tid in list(watched_ids):
                ev_path = get_job_dir(tid) / "events.jsonl"
                evs, new_off = read_job_events(ev_path, offsets.get(tid, 0))
                offsets[tid] = new_off
                for ev in evs:
                    print(format_event_line(ev), flush=True)
                    printed_any = True
                if tid not in finished and _job_done(tid):
                    # Drain any trailing events written right before exit
                    evs2, new_off2 = read_job_events(ev_path, offsets.get(tid, 0))
                    offsets[tid] = new_off2
                    for ev in evs2:
                        print(format_event_line(ev), flush=True)
                        printed_any = True
                    finished.add(tid)

            if not follow or len(finished) >= len(watched_ids):
                break
            await asyncio.sleep(poll_interval)
    except KeyboardInterrupt:
        return 0

    if not printed_any:
        for tid in watched_ids:
            info = inspect_job(tid)
            print(
                f"🧱 {tid} | status={info.get('status')} | turns={info.get('turns_completed', 0)} "
                f"| trace={info.get('progress_file', '')}",
                flush=True,
            )
    return 0


async def _cmd_jobs(args: argparse.Namespace) -> int:
    jobs = list_jobs(limit=args.limit)
    _print_json({"ok": True, "count": len(jobs), "jobs": jobs})
    return 0


async def _cmd_stop(args: argparse.Namespace) -> int:
    res = stop_job(args.task_id)
    _print_json(res)
    return 0 if res.get("ok") else 1


async def _run_one_batch_item(
    item: Any, idx: int, default_cwd: str, args: argparse.Namespace, sem: asyncio.Semaphore
) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {
            "name": f"task-{idx + 1}",
            "status": "failed",
            "error": f"Batch item at index {idx} must be a JSON object, got {type(item).__name__}",
        }
    async with sem:
        name = str(item.get("name") or item.get("worktree_name") or f"part-{idx + 1}")
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            return {"name": name, "status": "failed", "error": "Empty prompt in batch item"}
        cwd = str(item.get("cwd") or default_cwd)
        use_wt = bool(item.get("use_worktree", not args.no_worktree))
        wt_name = item.get("worktree_name") or (name if use_wt else None)
        model = item.get("model", args.model)
        effort = item.get("reasoning_effort", args.reasoning_effort)
        timeout = int(item.get("timeout", item.get("max_runtime", args.timeout)))
        idle_timeout = int(item.get("idle_timeout", args.idle_timeout))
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
            idle_timeout_seconds=idle_timeout,
            max_diff_chars=max_diff,
            strict_mcp_config=not args.allow_external_mcp,
            label=name,
            on_event=None if _is_quiet(args) else _stderr_event_printer,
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
        *[_run_one_batch_item(item, idx, args.cwd, args, sem) for idx, item in enumerate(items)],
        return_exceptions=True,
    )

    formatted: list[dict[str, Any]] = []
    all_ok = True
    for idx, res in enumerate(results):
        if isinstance(res, Exception):
            all_ok = False
            raw_item = items[idx]
            name = (
                raw_item.get("name", f"task-{idx + 1}")
                if isinstance(raw_item, dict)
                else f"task-{idx + 1}"
            )
            formatted.append({"name": name, "status": "failed", "error": str(res)})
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
            "default_idle_timeout_seconds": _resolve_idle_timeout(None),
            "default_max_runtime_seconds": _resolve_max_runtime(None),
            "error": ver_err.strip() if rc != 0 else None,
        }
    )
    return 0 if rc == 0 else 1


async def _cmd_stats(args: argparse.Namespace) -> int:
    stats_file = Path(args.stats_file) if args.stats_file else None
    entries = load_stats(days=args.days, stats_file=stats_file)
    ligong_summary = summarize_ligong_stats(entries)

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
        data: dict[str, Any] = {"ligong": ligong_summary}
        if brain_summary is not None:
            data["brain"] = brain_summary
        if codex_summary is not None:
            data["codex"] = codex_summary
        _print_json(data)
    else:
        print(format_stats_report(ligong_summary, brain_summary, codex_summary))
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
        prog="ligong",
        description=(
            "Ligong (力工) — Activity-watched, zero-polling CLI wrapper for qodercli with git worktree isolation. "
            f"Defaults: model={DEFAULT_MODEL_FALLBACK}, reasoning_effort={DEFAULT_REASONING_EFFORT_FALLBACK}, "
            f"idle_timeout={DEFAULT_IDLE_TIMEOUT_SECONDS}s, max_runtime={DEFAULT_MAX_RUNTIME_SECONDS}s."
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
        p.add_argument(
            "--idle-timeout",
            type=int,
            default=DEFAULT_IDLE_TIMEOUT_SECONDS,
            help=(
                "Stall watchdog in seconds: only interrupts if qodercli emits zero events for this long "
                f"(default: {DEFAULT_IDLE_TIMEOUT_SECONDS}, 0 = disabled)."
            ),
        )
        p.add_argument(
            "--max-runtime",
            "--timeout",
            dest="timeout",
            type=int,
            default=DEFAULT_MAX_RUNTIME_SECONDS,
            help=(
                "Overall safety ceiling in seconds per task "
                f"(default: {DEFAULT_MAX_RUNTIME_SECONDS}, 0 = unlimited; active tasks are NOT cut off early)."
            ),
        )
        p.add_argument("--max-diff-chars", type=int, default=25000, help="Max git diff chars in output (default: 25000).")
        p.add_argument("-q", "--quiet", action="store_true", help="Suppress live 1-line progress heartbeats on stderr.")

    def add_single_task_flags(p: argparse.ArgumentParser) -> None:
        add_common_exec_flags(p)
        p.add_argument("--worktree-name", default=None, help="Custom suffix for worktree dir and branch.")
        p.add_argument("-r", "--resume", default=None, help="Resume a previous qodercli session_id.")
        p.add_argument("-f", "--prompt-file", default=None, help="Read task prompt from a file.")
        p.add_argument("prompt", nargs="*", help="Task prompt (or pipe via stdin / --prompt-file).")

    # ligong run
    p_run = sub.add_parser("run", help="Run one task via qodercli and emit structured JSON + git diff.")
    add_single_task_flags(p_run)

    # ligong start (detached persistent background job)
    p_start = sub.add_parser(
        "start",
        help="Launch a detached persistent job that survives shell disconnects; check with `ligong wait` / `ligong status`.",
    )
    add_single_task_flags(p_start)

    # ligong status / wait / jobs / stop
    p_status = sub.add_parser("status", help="Inspect live progress or final result of a job by task_id.")
    p_status.add_argument("task_id", help="Job task_id (e.g. q-1a2b3c4d).")

    p_wait = sub.add_parser("wait", help="Wait for a detached job to finish and emit its full JSON result.")
    p_wait.add_argument("task_id", help="Job task_id (e.g. q-1a2b3c4d).")
    p_wait.add_argument(
        "--wait-seconds",
        type=int,
        default=0,
        help="Optional wait window in seconds (0 = wait until finished; never kills the job).",
    )
    p_wait.add_argument("-q", "--quiet", action="store_true", help="Suppress live progress lines on stderr while waiting.")
    p_wait.add_argument("--poll-interval", type=float, default=0.5, help=argparse.SUPPRESS)

    p_watch = sub.add_parser(
        "watch",
        help="Live-stream thinking & tool-call progress for active or recent ligong runs in your terminal.",
    )
    p_watch.add_argument("task_id", nargs="?", default=None, help="Optional task_id (defaults to all running jobs, or latest run).")
    p_watch.add_argument("--no-follow", action="store_true", help="Print recorded trace and exit immediately.")
    p_watch.add_argument("--poll-interval", type=float, default=0.5, help=argparse.SUPPRESS)

    p_jobs = sub.add_parser("jobs", help="List recent ligong runs and detached jobs.")
    p_jobs.add_argument("--limit", type=int, default=20, help="Max jobs to list (default: 20).")

    p_stop = sub.add_parser("stop", help="Gracefully stop a running detached job (SIGINT -> SIGTERM -> SIGKILL).")
    p_stop.add_argument("task_id", help="Job task_id to stop.")

    # internal detached worker entrypoint
    p_worker = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_worker.add_argument("--job-dir", required=True)

    # ligong batch
    p_batch = sub.add_parser(
        "batch",
        help="Run multiple subtasks in parallel inside one process (1 single wakeup when all finish).",
    )
    add_common_exec_flags(p_batch)
    p_batch.add_argument("--tasks-file", required=True, help="JSON file containing a list of {name, prompt, ...} tasks.")
    p_batch.add_argument("--concurrency", type=int, default=4, help="Max parallel qodercli workers (default: 4).")

    # ligong merge
    p_merge = sub.add_parser("merge", help="Commit worktree changes, merge branch into main repo, and clean up.")
    p_merge.add_argument("--repo", required=True, help="Path to main git repository.")
    p_merge.add_argument("--worktree", required=True, help="Path to the task worktree.")
    p_merge.add_argument("--branch", required=True, help="Branch name created for the task.")
    p_merge.add_argument("-m", "--message", default=None, help="Commit / merge message.")
    p_merge.add_argument("--no-cleanup", action="store_true", help="Keep worktree and branch after merge.")

    # ligong clean
    p_clean = sub.add_parser("clean", help="Remove a task worktree (and optionally delete its branch).")
    p_clean.add_argument("--repo", required=True, help="Path to main git repository.")
    p_clean.add_argument("--worktree", required=True, help="Path to the task worktree.")
    p_clean.add_argument("--branch", default=None, help="Optional branch name to delete.")
    p_clean.add_argument("--force", action="store_true", help="Force removal even with uncommitted changes.")

    # ligong models / doctor
    sub.add_parser("models", help="List available Qoder CLI models.")
    sub.add_parser("doctor", help="Quick health check for qodercli and ligong defaults.")

    # ligong setup
    p_setup = sub.add_parser(
        "setup",
        help="Install/refresh the Ligong worker rules for a Brain (antigravity/codex/claude).",
    )
    p_setup.add_argument("brain", choices=["antigravity", "codex", "claude"], help="Target brain to configure.")
    p_setup.add_argument("--with-mcp", action="store_true", help="Also configure the ligong MCP server (codex).")
    p_setup.add_argument("--dry-run", action="store_true", help="Preview changes without writing any files.")

    # ligong stats
    p_stats = sub.add_parser(
        "stats",
        help="Show token & workload telemetry for ligong tasks and Brain transcripts.",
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
        "start": _cmd_start,
        "status": _cmd_status,
        "wait": _cmd_wait,
        "watch": _cmd_watch,
        "jobs": _cmd_jobs,
        "stop": _cmd_stop,
        "_worker": _cmd_worker,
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
