from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mcp.server.mcpserver import MCPServer

mcp = MCPServer("qoder-mcp")

VALID_PERMISSION_MODES = {
    "default",
    "accept_edits",
    "bypass_permissions",
    "dont_ask",
    "auto",
}

DEFAULT_WORKTREE_ROOT = Path(
    os.environ.get(
        "QODER_MCP_WORKTREE_ROOT",
        str(Path.home() / ".cache" / "qoder-mcp" / "worktrees"),
    )
)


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


def _resolve_model(model: str | None) -> str | None:
    if model and model.strip():
        return model.strip()
    env_model = os.environ.get("QODER_DEFAULT_MODEL", "").strip()
    return env_model or None


def _sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.")
    return slug[:48] or uuid.uuid4().hex[:8]


async def _run_simple_cmd(
    cmd: list[str], cwd: str | None = None, timeout: float = 30.0
) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=cwd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        return -1, "", f"Command timed out after {timeout}s: {' '.join(cmd)}"
    return (
        proc.returncode if proc.returncode is not None else -1,
        stdout_b.decode("utf-8", errors="replace"),
        stderr_b.decode("utf-8", errors="replace"),
    )


async def _get_git_toplevel(path: str) -> str | None:
    rc, out, _ = await _run_simple_cmd(
        ["git", "rev-parse", "--show-toplevel"], cwd=path, timeout=10.0
    )
    if rc == 0 and out.strip():
        return out.strip()
    return None


async def _create_worktree(
    repo_root: str, task_id: str, worktree_name: str | None = None
) -> tuple[str, str]:
    slug = _sanitize_slug(worktree_name or task_id)
    repo_name = _sanitize_slug(Path(repo_root).name)
    worktree_dir = DEFAULT_WORKTREE_ROOT / repo_name / slug
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    branch = f"qoder/{slug}"

    rc, _, err = await _run_simple_cmd(
        ["git", "worktree", "add", "-b", branch, str(worktree_dir), "HEAD"],
        cwd=repo_root,
        timeout=30.0,
    )
    if rc != 0:
        raise RuntimeError(f"Failed to create git worktree at {worktree_dir}: {err.strip()}")
    return str(worktree_dir), branch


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


async def _collect_git_changes(
    exec_cwd: str, max_diff_chars: int = 20000
) -> tuple[str, str, str]:
    git_root = await _get_git_toplevel(exec_cwd)
    if not git_root:
        return "", "", ""

    _, status_out, _ = await _run_simple_cmd(
        ["git", "status", "--short"], cwd=exec_cwd, timeout=15.0
    )
    _, stat_out, _ = await _run_simple_cmd(
        ["git", "diff", "--stat", "HEAD"], cwd=exec_cwd, timeout=15.0
    )
    _, diff_out, _ = await _run_simple_cmd(
        ["git", "diff", "HEAD"], cwd=exec_cwd, timeout=20.0
    )

    if len(diff_out) > max_diff_chars:
        diff_out = (
            diff_out[:max_diff_chars]
            + f"\n\n... [truncated: total {len(diff_out)} chars, limit {max_diff_chars}] ..."
        )

    return status_out.strip(), stat_out.strip(), diff_out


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
        reasoning_effort=reasoning_effort,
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
    max_diff_chars: int = 20000,
) -> dict[str, Any]:
    """Run a coding task synchronously via qodercli and return structured output + git diff.

    Args:
        prompt: Clear, self-contained task specification for Qoder (include target files and test commands).
        cwd: Absolute path to the target repository or directory.
        use_worktree: If True and cwd is a git repo, isolate execution in a new git worktree (recommended).
        worktree_name: Optional custom suffix for the worktree directory and branch (qoder/<name>).
        model: Optional Qoder model name (call list_qoder_models to inspect available models).
        reasoning_effort: Optional reasoning effort level supported by qodercli.
        permission_mode: qodercli permission mode (default: bypass_permissions for headless runs).
        resume_session_id: Optional session_id from a previous Qoder run to continue/fix work.
        append_system_prompt: Optional extra constraints appended to Qoder's system prompt.
        timeout_seconds: Hard timeout in seconds before killing qodercli (default: 600).
        max_diff_chars: Maximum characters of git diff returned (default: 20000).
    """
    record = await _prepare_task_record(
        prompt,
        cwd,
        use_worktree=use_worktree,
        worktree_name=worktree_name,
        model=model,
    )
    await _execute_task(
        record,
        reasoning_effort=reasoning_effort,
        permission_mode=permission_mode,
        resume_session_id=resume_session_id,
        append_system_prompt=append_system_prompt,
        timeout_seconds=timeout_seconds,
        max_diff_chars=max_diff_chars,
    )
    return record.to_full_dict()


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
    repo_root = await _get_git_toplevel(str(Path(repo_dir).expanduser().resolve()))
    if not repo_root:
        return {"ok": False, "error": f"Not a git repository: {repo_dir}"}

    branch_to_delete: str | None = None
    worktree_path = task_id_or_path
    record = _TASKS.get(task_id_or_path)
    if record and record.worktree_path:
        worktree_path = record.worktree_path
        branch_to_delete = record.branch

    rm_cmd = ["git", "worktree", "remove"]
    if force:
        rm_cmd.append("--force")
    rm_cmd.append(worktree_path)

    rc, out, err = await _run_simple_cmd(rm_cmd, cwd=repo_root, timeout=30.0)
    if rc != 0:
        return {
            "ok": False,
            "worktree_path": worktree_path,
            "error": err.strip() or out.strip(),
        }

    branch_deleted = False
    branch_error: str | None = None
    if delete_branch and branch_to_delete:
        flag = "-D" if force else "-d"
        b_rc, _, b_err = await _run_simple_cmd(
            ["git", "branch", flag, branch_to_delete], cwd=repo_root, timeout=15.0
        )
        branch_deleted = b_rc == 0
        if not branch_deleted:
            branch_error = b_err.strip()

    return {
        "ok": True,
        "worktree_path": worktree_path,
        "branch": branch_to_delete,
        "branch_deleted": branch_deleted,
        "branch_error": branch_error,
    }


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
