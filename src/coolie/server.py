from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

from .git_ops import (
    DEFAULT_WORKTREE_ROOT,
    collect_git_changes as _collect_git_changes,
    create_worktree as _create_worktree,
    get_git_toplevel as _get_git_toplevel,
    merge_worktree_branch,
    remove_worktree as _remove_worktree,
    run_simple_cmd as _run_simple_cmd,
    sanitize_slug as _sanitize_slug,
)

MCP_INSTRUCTIONS = (
    "Use qoder-mcp to delegate coding tasks to local qodercli in isolated git worktrees. "
    "Workflow: (1) Call dispatch_to_qoder with a clear, self-contained spec (files, interfaces, test command). "
    "It waits up to wait_seconds (default 120s) to avoid MCP client timeouts; if the task is still running, "
    "it keeps executing in the background and returns status='running' with a task_id. "
    "(2) Whenever status=='running', call wait_qoder_task(task_id) until finished. "
    "(3) For multiple independent subtasks, call start_qoder_task in parallel and then wait_qoder_task on each. "
    "(4) Review the returned git_diff; if good, call merge_qoder_worktree(repo_dir, task_id) to commit, merge, and clean up. "
    "If fixes are needed, re-run with resume_session_id or discard via cleanup_qoder_worktree."
)

mcp = MCPServer("qoder-mcp", instructions=MCP_INSTRUCTIONS)

MAX_SAFE_WAIT_SECONDS = 150

VALID_PERMISSION_MODES = {
    "default",
    "accept_edits",
    "bypass_permissions",
    "dont_ask",
    "auto",
}


@dataclass
class TaskRecord:
    task_id: str
    prompt: str
    repo_dir: str
    exec_cwd: str
    worktree_path: str | None = None
    branch: str | None = None
    model: str | None = None
    status: str = "running"  # running | completed | failed | timeout | cancelled
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    exit_code: int | None = None
    result: Any = None
    session_id: str | None = None
    stderr: str = ""
    git_status: str = ""
    git_diff_stat: str = ""
    git_diff: str = ""
    error: str | None = None
    _proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    _bg_task: asyncio.Task[None] | None = field(default=None, repr=False)

    def to_summary(self) -> dict[str, Any]:
        end = self.finished_at or time.time()
        return {
            "task_id": self.task_id,
            "status": self.status,
            "model": self.model,
            "repo_dir": self.repo_dir,
            "exec_cwd": self.exec_cwd,
            "worktree_path": self.worktree_path,
            "branch": self.branch,
            "session_id": self.session_id,
            "exit_code": self.exit_code,
            "duration_seconds": round(end - self.started_at, 2),
            "error": self.error,
        }

    def to_full_dict(self) -> dict[str, Any]:
        data = self.to_summary()
        data.update(
            {
                "result": self.result,
                "stderr": self.stderr,
                "git_status": self.git_status,
                "git_diff_stat": self.git_diff_stat,
                "git_diff": self.git_diff,
            }
        )
        return data


_TASKS: dict[str, TaskRecord] = {}


def _resolve_qoder_bin() -> str:
    env_bin = os.environ.get("QODERCLI_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("qodercli")
    if found:
        return found
    local_bin = Path.home() / ".local" / "bin" / "qodercli"
    if local_bin.exists():
        return str(local_bin)
    return "qodercli"


DEFAULT_MODEL_FALLBACK = "DeepSeek-V4-Pro"
DEFAULT_REASONING_EFFORT_FALLBACK = "high"


def _resolve_model(model: str | None) -> str | None:
    if model and model.strip():
        return model.strip()
    env_model = os.environ.get("QODER_DEFAULT_MODEL")
    if env_model is not None:
        return env_model.strip() or None
    return DEFAULT_MODEL_FALLBACK


def _resolve_reasoning_effort(reasoning_effort: str | None) -> str | None:
    if reasoning_effort and reasoning_effort.strip():
        return reasoning_effort.strip()
    env_effort = os.environ.get("QODER_DEFAULT_REASONING_EFFORT")
    if env_effort is not None:
        return env_effort.strip() or None
    return DEFAULT_REASONING_EFFORT_FALLBACK


def _build_qoder_command(
    prompt: str,
    exec_cwd: str,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    permission_mode: str = "bypass_permissions",
    resume_session_id: str | None = None,
    append_system_prompt: str | None = None,
) -> list[str]:
    if permission_mode not in VALID_PERMISSION_MODES:
        raise ValueError(
            f"Invalid permission_mode '{permission_mode}'. "
            f"Must be one of: {', '.join(sorted(VALID_PERMISSION_MODES))}"
        )

    cmd = [
        _resolve_qoder_bin(),
        "-p",
        "-o",
        "json",
        "-w",
        exec_cwd,
        "--permission-mode",
        permission_mode,
    ]
    if model:
        cmd.extend(["-m", model])
    if reasoning_effort:
        cmd.extend(["--reasoning-effort", reasoning_effort])
    if resume_session_id:
        cmd.extend(["-r", resume_session_id])
    if append_system_prompt:
        cmd.extend(["--append-system-prompt", append_system_prompt])
    cmd.extend(["--", prompt])
    return cmd


def _parse_qoder_output(raw_stdout: str) -> tuple[Any, str | None]:
    text = raw_stdout.strip()
    if not text:
        return "", None

    # 1) Single JSON object
    try:
        parsed = json.loads(text)
        session_id = _extract_session_id(parsed)
        return parsed, session_id
    except json.JSONDecodeError:
        pass

    # 2) NDJSON / JSON lines (take all valid JSON lines)
    events: list[Any] = []
    session_id: str | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            events.append(obj)
            if not session_id:
                session_id = _extract_session_id(obj)
        except json.JSONDecodeError:
            continue

    if events:
        # Return the last event if it looks like a final result, else all events
        last = events[-1]
        if isinstance(last, dict) and any(
            k in last for k in ("result", "content", "message", "output", "text")
        ):
            return last, session_id
        return events, session_id

    # 3) Plain text fallback
    return text, None


def _extract_session_id(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for key in ("session_id", "sessionId", "conversation_id", "conversationId"):
            val = obj.get(key)
            if isinstance(val, str) and val:
                return val
    return None


async def _execute_task(
    record: TaskRecord,
    *,
    reasoning_effort: str | None,
    permission_mode: str,
    resume_session_id: str | None,
    append_system_prompt: str | None,
    timeout_seconds: int,
    max_diff_chars: int,
) -> None:
    cmd = _build_qoder_command(
        record.prompt,
        record.exec_cwd,
        model=record.model,
        reasoning_effort=_resolve_reasoning_effort(reasoning_effort),
        permission_mode=permission_mode,
        resume_session_id=resume_session_id,
        append_system_prompt=append_system_prompt,
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=record.exec_cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        record._proc = proc
        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_seconds
            )
            record.exit_code = proc.returncode
            stdout_text = stdout_b.decode("utf-8", errors="replace")
            record.stderr = stderr_b.decode("utf-8", errors="replace").strip()
            record.result, record.session_id = _parse_qoder_output(stdout_text)
            record.status = "completed" if proc.returncode == 0 else "failed"
            if proc.returncode != 0 and not record.error:
                record.error = f"qodercli exited with code {proc.returncode}"
        except asyncio.TimeoutError:
            proc.kill()
            stdout_b, stderr_b = await proc.communicate()
            record.exit_code = -1
            record.stderr = stderr_b.decode("utf-8", errors="replace").strip()
            record.result, record.session_id = _parse_qoder_output(
                stdout_b.decode("utf-8", errors="replace")
            )
            record.status = "timeout"
            record.error = f"qodercli timed out after {timeout_seconds}s"
    except asyncio.CancelledError:
        if record._proc and record._proc.returncode is None:
            record._proc.kill()
            await record._proc.communicate()
        record.status = "cancelled"
        record.error = "Task was cancelled"
        raise
    except Exception as exc:
        record.status = "failed"
        record.error = str(exc)
    finally:
        record._proc = None
        record.finished_at = time.time()
        try:
            (
                record.git_status,
                record.git_diff_stat,
                record.git_diff,
            ) = await _collect_git_changes(
                record.exec_cwd, max_diff_chars=max_diff_chars
            )
        except Exception:
            pass


async def _prepare_task_record(
    prompt: str,
    cwd: str,
    *,
    use_worktree: bool,
    worktree_name: str | None,
    model: str | None,
) -> TaskRecord:
    cwd_path = Path(cwd).expanduser().resolve()
    if not cwd_path.is_dir():
        raise ValueError(f"Working directory does not exist: {cwd_path}")

    task_id = f"q-{uuid.uuid4().hex[:8]}"
    exec_cwd = str(cwd_path)
    worktree_path: str | None = None
    branch: str | None = None

    if use_worktree:
        repo_root = await _get_git_toplevel(str(cwd_path))
        if repo_root:
            worktree_path, branch = await _create_worktree(
                repo_root, task_id, worktree_name=worktree_name
            )
            exec_cwd = worktree_path

    effective_model = _resolve_model(model)
    record = TaskRecord(
        task_id=task_id,
        prompt=prompt,
        repo_dir=str(cwd_path),
        exec_cwd=exec_cwd,
        worktree_path=worktree_path,
        branch=branch,
        model=effective_model,
    )
    _TASKS[task_id] = record
    return record


@mcp.tool()
async def list_qoder_models() -> dict[str, Any]:
    """List available models configured for the local qodercli account."""
    rc, out, err = await _run_simple_cmd(
        [_resolve_qoder_bin(), "--list-models"], timeout=30.0
    )
    models = [
        line.strip()
        for line in out.splitlines()
        if line.strip() and line.strip().upper() != "MODEL"
    ]
    return {
        "ok": rc == 0,
        "models": models,
        "raw_output": out.strip(),
        "stderr": err.strip(),
    }


async def _await_task_safely(record: TaskRecord, wait_seconds: int) -> dict[str, Any]:
    """Wait up to min(wait_seconds, MAX_SAFE_WAIT_SECONDS) without cancelling the background task."""
    capped_wait = max(1, min(wait_seconds, MAX_SAFE_WAIT_SECONDS))
    bg = record._bg_task
    if bg and not bg.done():
        try:
            await asyncio.wait_for(asyncio.shield(bg), timeout=capped_wait)
        except asyncio.TimeoutError:
            summary = record.to_summary()
            summary["next_action"] = (
                f"Task is still running in the background after waiting {capped_wait}s. "
                f"Call wait_qoder_task(task_id='{record.task_id}') to keep waiting until completion."
            )
            return summary
    return record.to_full_dict()


@mcp.tool()
async def dispatch_to_qoder(
    prompt: str,
    cwd: str,
    use_worktree: bool = True,
    worktree_name: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    permission_mode: str = "bypass_permissions",
    resume_session_id: str | None = None,
    append_system_prompt: str | None = None,
    timeout_seconds: int = 600,
    wait_seconds: int = 120,
    max_diff_chars: int = 20000,
) -> dict[str, Any]:
    """Run a coding task via qodercli and return structured output + git diff.

    Automatically shields against MCP client timeouts: waits up to `wait_seconds` (capped at 150s).
    If the task finishes in time, returns the full result and git diff immediately.
    If still running, it continues in the background and returns status='running' with `task_id`
    so you can call `wait_qoder_task(task_id)` to finish waiting without losing progress.

    Args:
        prompt: Clear, self-contained task specification for Qoder (include target files and test commands).
        cwd: Absolute path to the target repository or directory.
        use_worktree: If True and cwd is a git repo, isolate execution in a new git worktree (recommended).
        worktree_name: Optional custom suffix for the worktree directory and branch (qoder/<name>).
        model: Optional Qoder model name (defaults to QODER_DEFAULT_MODEL env var if set).
        reasoning_effort: Optional reasoning effort level supported by qodercli.
        permission_mode: qodercli permission mode (default: bypass_permissions for headless runs).
        resume_session_id: Optional session_id from a previous Qoder run to continue/fix work.
        append_system_prompt: Optional extra constraints appended to Qoder's system prompt.
        timeout_seconds: Hard timeout in seconds before killing qodercli (default: 600).
        wait_seconds: Max seconds to wait in this call before returning status='running' (default: 120, max: 150).
        max_diff_chars: Maximum characters of git diff returned (default: 20000).
    """
    record = await _prepare_task_record(
        prompt,
        cwd,
        use_worktree=use_worktree,
        worktree_name=worktree_name,
        model=model,
    )
    record._bg_task = asyncio.create_task(
        _execute_task(
            record,
            reasoning_effort=reasoning_effort,
            permission_mode=permission_mode,
            resume_session_id=resume_session_id,
            append_system_prompt=append_system_prompt,
            timeout_seconds=timeout_seconds,
            max_diff_chars=max_diff_chars,
        )
    )
    return await _await_task_safely(record, wait_seconds)


@mcp.tool()
async def wait_qoder_task(task_id: str, wait_seconds: int = 120) -> dict[str, Any]:
    """Wait up to `wait_seconds` (max 150s) for a running Qoder task to finish and return its full result + git diff.

    If still running when the wait window elapses, returns status='running' without cancelling the task;
    simply call wait_qoder_task again.
    """
    record = _TASKS.get(task_id)
    if not record:
        return {"error": f"Unknown task_id: {task_id}"}
    return await _await_task_safely(record, wait_seconds)


@mcp.tool()
async def start_qoder_task(
    prompt: str,
    cwd: str,
    use_worktree: bool = True,
    worktree_name: str | None = None,
    model: str | None = None,
    reasoning_effort: str | None = None,
    permission_mode: str = "bypass_permissions",
    resume_session_id: str | None = None,
    append_system_prompt: str | None = None,
    timeout_seconds: int = 600,
    max_diff_chars: int = 20000,
) -> dict[str, Any]:
    """Launch a qodercli task in the background so multiple tasks can run in parallel.

    Returns immediately with task_id, worktree_path, and branch. Poll with get_qoder_task(task_id).
    """
    record = await _prepare_task_record(
        prompt,
        cwd,
        use_worktree=use_worktree,
        worktree_name=worktree_name,
        model=model,
    )
    record._bg_task = asyncio.create_task(
        _execute_task(
            record,
            reasoning_effort=reasoning_effort,
            permission_mode=permission_mode,
            resume_session_id=resume_session_id,
            append_system_prompt=append_system_prompt,
            timeout_seconds=timeout_seconds,
            max_diff_chars=max_diff_chars,
        )
    )
    return record.to_summary()


@mcp.tool()
async def get_qoder_task(task_id: str) -> dict[str, Any]:
    """Get the current status and (once finished) full result and git diff of a background Qoder task."""
    record = _TASKS.get(task_id)
    if not record:
        return {"error": f"Unknown task_id: {task_id}"}
    if record.status == "running":
        return record.to_summary()
    return record.to_full_dict()


@mcp.tool()
async def list_qoder_tasks() -> dict[str, Any]:
    """List all Qoder tasks tracked during this MCP server session."""
    return {"tasks": [rec.to_summary() for rec in _TASKS.values()]}


@mcp.tool()
async def cancel_qoder_task(task_id: str) -> dict[str, Any]:
    """Cancel a running background Qoder task and terminate its subprocess."""
    record = _TASKS.get(task_id)
    if not record:
        return {"error": f"Unknown task_id: {task_id}"}
    if record._bg_task and not record._bg_task.done():
        record._bg_task.cancel()
        try:
            await record._bg_task
        except asyncio.CancelledError:
            pass
    return record.to_summary()


@mcp.tool()
async def cleanup_qoder_worktree(
    repo_dir: str,
    task_id_or_path: str,
    delete_branch: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Remove a git worktree created for a Qoder task (and optionally delete its branch).

    Args:
        repo_dir: Path to the main git repository.
        task_id_or_path: Either a task_id returned by dispatch/start_qoder_task, or the absolute worktree_path.
        delete_branch: If True, also deletes the qoder/<name> git branch after removing the worktree.
        force: If True, passes --force to `git worktree remove` (and -D to branch delete).
    """
    branch_to_delete: str | None = None
    worktree_path = task_id_or_path
    record = _TASKS.get(task_id_or_path)
    if record and record.worktree_path:
        worktree_path = record.worktree_path
        branch_to_delete = record.branch

    return await _remove_worktree(
        repo_dir,
        worktree_path,
        branch=branch_to_delete,
        delete_branch=delete_branch,
        force=force,
    )


@mcp.tool()
async def merge_qoder_worktree(
    repo_dir: str,
    task_id: str,
    commit_message: str | None = None,
    cleanup: bool = True,
) -> dict[str, Any]:
    """Commit a Qoder task's worktree changes and merge its branch into the main branch.

    Args:
        repo_dir: Path to the main git repository (must have a clean working tree).
        task_id: task_id returned by dispatch/start_qoder_task (must have a worktree and branch).
        commit_message: Optional message used for the worktree commit and the merge commit.
        cleanup: If True, removes the worktree and deletes the branch after a successful merge.
    """
    record = _TASKS.get(task_id)
    if not record:
        return {"ok": False, "conflict": False, "error": f"Unknown task_id: {task_id}"}
    if not record.worktree_path or not record.branch:
        return {
            "ok": False,
            "conflict": False,
            "error": f"Task {task_id} has no worktree/branch to merge",
        }
    return await merge_worktree_branch(
        repo_dir,
        record.worktree_path,
        record.branch,
        commit_message=commit_message,
        cleanup=cleanup,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
