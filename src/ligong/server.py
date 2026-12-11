from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import signal
import time
import uuid
from collections.abc import Callable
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
from .jobs import (
    append_job_event,
    append_progress_entry,
    append_progress_footer,
    atomic_write_json,
    get_job_dir,
    init_progress_log,
)
from .stats import estimate_tokens, record_task_stats

MCP_INSTRUCTIONS = (
    "Use ligong-qoder-mcp to delegate coding/review tasks to local qodercli in isolated git worktrees. "
    "Workflow: (1) Call dispatch_to_qoder with a clear, scoped spec (target files, interfaces, test command). "
    "It waits up to wait_seconds (default 120s) to avoid MCP client timeouts; if still running, it continues "
    "in the background with an activity-based idle watchdog (not a short wall-clock kill) and returns "
    "status='running' with live turns_completed and last_activity. "
    "(2) Call wait_qoder_task(task_id) until finished. "
    "(3) Review the returned result and git_diff; call merge_qoder_worktree(repo_dir, task_id) to merge & clean up, "
    "or cleanup_qoder_worktree to discard."
)

mcp = MCPServer("ligong-qoder-mcp", instructions=MCP_INSTRUCTIONS)

MAX_SAFE_WAIT_SECONDS = 150
DEFAULT_MODEL_FALLBACK = "Qwen4-Max"
DEFAULT_REASONING_EFFORT_FALLBACK = "max"
DEFAULT_IDLE_TIMEOUT_SECONDS = 300
DEFAULT_MAX_RUNTIME_SECONDS = 3600
DEFAULT_EFFICIENCY_PROMPT = (
    "Work efficiently and stay strictly within the requested scope. "
    "Batch file reads in parallel, start editing or writing deliverables early once you have enough context, "
    "and avoid redundant exploration or unrelated edits. "
    "For analysis, review, or report tasks that write to an output file, persist incremental findings early "
    "instead of holding everything until the final turn. "
    "Never run recursive grep or full-directory scans over directories containing large binary, database, "
    "or archive files—always target specific text/source files explicitly. "
    "Do NOT run heavy multi-minute native/source builds or large network downloads "
    "unless explicitly requested—run only fast targeted syntax/unit checks and return a concise, structured final response."
)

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
    reasoning_effort: str | None = None
    status: str = "running"  # running | completed | failed | timeout | cancelled
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    exit_code: int | None = None
    turns_completed: int = 0
    last_activity: str = "starting"
    last_assistant_text: str = ""
    last_thinking: str = ""
    progress_notes: list[str] = field(default_factory=list)
    tool_trace: list[str] = field(default_factory=list)
    in_tool_call: bool = False
    last_event_at: float = field(default_factory=time.monotonic)
    last_event_ts: float = field(default_factory=time.time)
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS
    max_runtime_seconds: int = DEFAULT_MAX_RUNTIME_SECONDS
    timeout_reason: str | None = None  # None | idle_timeout | max_runtime
    termination_method: str | None = None  # None | sigint | sigterm | sigkill | exited
    label: str | None = None
    job_dir: str | None = None
    progress_file: str | None = None
    events_file: str | None = None
    result_file: str | None = None
    result: Any = None
    session_id: str | None = None
    stderr: str = ""
    git_status: str = ""
    git_diff_stat: str = ""
    git_diff: str = ""
    error: str | None = None
    duration_api_ms: int = 0
    context_usage_ratio: float = 0.0
    reported_input_tokens: int = 0
    reported_output_tokens: int = 0
    _proc: asyncio.subprocess.Process | None = field(default=None, repr=False)
    _bg_task: asyncio.Task[None] | None = field(default=None, repr=False)
    _on_event: Callable[[dict[str, Any]], None] | None = field(default=None, repr=False)

    def accumulated_partial_text(self, max_chars: int = 6000) -> str:
        if self.progress_notes:
            joined = "\n\n".join(self.progress_notes)
            if len(joined) > max_chars:
                return "...\n" + joined[-max_chars:]
            return joined
        return self.last_assistant_text

    def is_session_resumable(self) -> bool:
        if not self.session_id:
            return False
        if self.in_tool_call:
            return False
        if self.termination_method == "sigkill":
            return False
        return True

    def build_recovery_hint(self) -> str | None:
        cwd_q = shlex.quote(self.exec_cwd)
        if self.is_session_resumable():
            return (
                f"ligong run --cwd {cwd_q} --no-worktree "
                f"-r {self.session_id} 'Wrap up and output the final concise report now.'"
            )
        if self.progress_file:
            pf_q = shlex.quote(self.progress_file)
            return (
                f"ligong run --cwd {cwd_q} --no-worktree "
                f"'Read prior progress from {pf_q} (previous run interrupted at {self.last_activity}); "
                f"finish only the remaining steps and produce the final output without redoing completed work.'"
            )
        if self.session_id or self.last_assistant_text:
            return (
                f"ligong run --cwd {cwd_q} --no-worktree "
                f"'Previous run was interrupted mid-tool ({self.last_activity}); "
                f"inspect existing edits/files and finish the remaining work cleanly.'"
            )
        return None

    def to_summary(self) -> dict[str, Any]:
        end = self.finished_at or time.time()
        idle_s = round(max(0.0, time.monotonic() - self.last_event_at), 2) if self.status == "running" else 0.0
        summary: dict[str, Any] = {
            "task_id": self.task_id,
            "status": self.status,
            "model": self.model,
            "reasoning_effort": self.reasoning_effort,
            "repo_dir": self.repo_dir,
            "exec_cwd": self.exec_cwd,
            "worktree_path": self.worktree_path,
            "branch": self.branch,
            "session_id": self.session_id,
            "exit_code": self.exit_code,
            "turns_completed": self.turns_completed,
            "last_activity": self.last_activity,
            "duration_seconds": round(end - self.started_at, 2),
            "idle_seconds": idle_s,
            "error": self.error,
        }
        if self.progress_file:
            summary["progress_file"] = self.progress_file
        if self.job_dir:
            summary["job_dir"] = self.job_dir
        return summary

    def to_full_dict(self) -> dict[str, Any]:
        data = self.to_summary()
        data.update(
            {
                "result": self.result,
                "stderr": self.stderr,
                "git_status": self.git_status,
                "git_diff_stat": self.git_diff_stat,
                "git_diff": self.git_diff,
                "idle_timeout_seconds": self.idle_timeout_seconds,
                "max_runtime_seconds": self.max_runtime_seconds,
                "usage": {
                    "reported_input_tokens": self.reported_input_tokens,
                    "reported_output_tokens": self.reported_output_tokens,
                    "context_usage_ratio": self.context_usage_ratio,
                    "duration_api_ms": self.duration_api_ms,
                    "estimated_prompt_tokens": estimate_tokens(self.prompt),
                    "estimated_output_tokens": estimate_tokens(_output_text(self)),
                },
            }
        )
        if self.result_file:
            data["result_file"] = self.result_file
        if self.status in ("timeout", "failed", "cancelled"):
            partial = self.accumulated_partial_text()
            if partial and not self.result:
                data["partial_text"] = partial
            if self.tool_trace:
                data["tool_trace_tail"] = self.tool_trace[-10:]
            if self.timeout_reason:
                data["timeout_reason"] = self.timeout_reason
            if self.termination_method:
                data["termination_method"] = self.termination_method
            resumable = self.is_session_resumable()
            data["session_resumable"] = resumable
            hint = self.build_recovery_hint()
            if hint:
                data["resume_hint"] = hint
        return data


_TASKS: dict[str, TaskRecord] = {}


def _output_text(record: TaskRecord) -> str:
    if record.last_assistant_text:
        return record.last_assistant_text
    if isinstance(record.result, str):
        return record.result
    return ""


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


def _resolve_int_setting(value: int | float | None, env_var: str, fallback: int) -> int:
    if value is not None:
        return max(0, int(value))
    raw = os.environ.get(env_var, "").strip()
    if raw:
        try:
            return max(0, int(raw))
        except ValueError:
            pass
    return fallback


def _resolve_idle_timeout(idle_timeout_seconds: int | float | None) -> int:
    return _resolve_int_setting(
        idle_timeout_seconds, "LIGONG_IDLE_TIMEOUT", DEFAULT_IDLE_TIMEOUT_SECONDS
    )


def _resolve_max_runtime(timeout_seconds: int | float | None) -> int:
    return _resolve_int_setting(
        timeout_seconds, "LIGONG_MAX_RUNTIME", DEFAULT_MAX_RUNTIME_SECONDS
    )


def _build_qoder_command(
    prompt: str,
    exec_cwd: str,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
    permission_mode: str = "bypass_permissions",
    resume_session_id: str | None = None,
    append_system_prompt: str | None = None,
    strict_mcp_config: bool = True,
    output_format: str = "stream-json",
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
        output_format,
        "-w",
        exec_cwd,
        "--permission-mode",
        permission_mode,
    ]
    if strict_mcp_config:
        cmd.append("--strict-mcp-config")
    if model:
        cmd.extend(["-m", model])
    if reasoning_effort:
        cmd.extend(["--reasoning-effort", reasoning_effort])
    if resume_session_id:
        cmd.extend(["-r", resume_session_id])

    combined_sys = DEFAULT_EFFICIENCY_PROMPT
    if append_system_prompt and append_system_prompt.strip():
        combined_sys = f"{DEFAULT_EFFICIENCY_PROMPT}\n\n{append_system_prompt.strip()}"
    cmd.extend(["--append-system-prompt", combined_sys])

    cmd.extend(["--", prompt])
    return cmd


def _extract_session_id(obj: Any) -> str | None:
    if isinstance(obj, dict):
        for key in ("session_id", "sessionId", "conversation_id", "conversationId"):
            val = obj.get(key)
            if isinstance(val, str) and val:
                return val
    return None


def _parse_assistant_event(
    obj: dict[str, Any],
) -> tuple[str | None, str | None, str | None, list[str]]:
    """Return (activity_label, text_content, thinking_content, tool_labels) from an assistant event."""
    msg = obj.get("message")
    if not isinstance(msg, dict):
        return None, None, None, []

    tools: list[str] = []
    texts: list[str] = []
    thinkings: list[str] = []

    for key in ("reasoning_content", "thinking", "reasoning"):
        top_think = msg.get(key)
        if isinstance(top_think, str) and top_think.strip():
            thinkings.append(top_think.strip())

    content = msg.get("content")
    if isinstance(content, list):
        for block in content:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_use":
                name = block.get("name", "tool")
                inp = block.get("input")
                detail = ""
                if isinstance(inp, dict):
                    for key in ("file_path", "path", "command", "pattern"):
                        v = inp.get(key)
                        if isinstance(v, str) and v:
                            detail = v[:60]
                            break
                tools.append(f"{name}({detail})" if detail else str(name))
            elif btype in ("thinking", "reasoning", "thought"):
                t = block.get("thinking") or block.get("text") or block.get("reasoning")
                if isinstance(t, str) and t.strip():
                    thinkings.append(t.strip())
            elif btype == "text":
                t = block.get("text")
                if isinstance(t, str) and t.strip():
                    texts.append(t.strip())

    activity = None
    if tools:
        activity = "tool:" + ", ".join(tools[:3])
    elif texts:
        snippet = texts[-1].replace("\n", " ")[:100]
        activity = f"text:{snippet}"
    elif thinkings:
        snippet = thinkings[-1].replace("\n", " ")[:100]
        activity = f"thinking:{snippet}"

    full_text = "\n".join(texts) if texts else None
    full_thinking = "\n".join(thinkings) if thinkings else None
    return activity, full_text, full_thinking, tools


def _summarize_assistant_event(obj: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return (activity_label, text_content) from a stream-json assistant event."""
    activity, full_text, _, _ = _parse_assistant_event(obj)
    return activity, full_text


def _emit_task_event(record: TaskRecord, event: dict[str, Any]) -> None:
    payload = dict(event)
    payload.setdefault("task_id", record.task_id)
    payload.setdefault("label", record.label or record.task_id)
    payload.setdefault("elapsed_seconds", round(max(0.0, time.time() - record.started_at), 2))
    payload.setdefault("time", time.strftime("%H:%M:%S"))
    payload.setdefault("ts", time.time())
    if record.events_file:
        try:
            append_job_event(Path(record.events_file), payload)
        except OSError:
            pass
    if record._on_event is not None:
        try:
            record._on_event(payload)
        except Exception:
            pass


def _write_task_meta(record: TaskRecord, *, worker_pid: int | None = None) -> None:
    if not record.job_dir:
        return
    meta_path = Path(record.job_dir) / "meta.json"
    meta: dict[str, Any] = {
        "task_id": record.task_id,
        "label": record.label or record.task_id,
        "status": record.status,
        "model": record.model,
        "reasoning_effort": record.reasoning_effort,
        "repo_dir": record.repo_dir,
        "exec_cwd": record.exec_cwd,
        "worktree_path": record.worktree_path,
        "branch": record.branch,
        "session_id": record.session_id,
        "turns_completed": record.turns_completed,
        "last_activity": record.last_activity,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "last_event_ts": record.last_event_ts,
        "idle_timeout_seconds": record.idle_timeout_seconds,
        "max_runtime_seconds": record.max_runtime_seconds,
        "in_tool_call": record.in_tool_call,
        "job_dir": record.job_dir,
        "progress_file": record.progress_file,
        "events_file": record.events_file,
        "result_file": record.result_file,
        "pid": os.getpid(),
        "worker_pid": worker_pid if worker_pid is not None else os.getpid(),
        "child_pid": record._proc.pid if record._proc is not None else None,
    }
    try:
        atomic_write_json(meta_path, meta)
    except OSError:
        pass


def _ingest_stream_line(record: TaskRecord, line: str) -> None:
    line = line.strip()
    if not line:
        return

    record.last_event_at = time.monotonic()
    record.last_event_ts = time.time()

    try:
        obj = json.loads(line)
    except json.JSONDecodeError:
        return

    if not isinstance(obj, dict):
        return

    sid = _extract_session_id(obj)
    if sid and not record.session_id:
        record.session_id = sid

    etype = obj.get("type")

    if etype in ("assistant", "result"):
        usage = obj.get("usage")
        if isinstance(usage, dict):
            ratio = usage.get("context_usage_ratio")
            if ratio:
                try:
                    record.context_usage_ratio = max(
                        record.context_usage_ratio, float(ratio)
                    )
                except (TypeError, ValueError):
                    pass

    if etype == "system":
        subtype = obj.get("subtype")
        if subtype == "init":
            record.last_activity = "initialized"
            _write_task_meta(record)
    elif etype == "user":
        # tool_result events come back as user messages in stream-json
        record.in_tool_call = False
        _write_task_meta(record)
    elif etype == "assistant":
        record.turns_completed += 1
        activity, text, thinking, tools = _parse_assistant_event(obj)
        has_tools = bool(tools)
        record.in_tool_call = has_tools
        if activity:
            record.last_activity = f"turn {record.turns_completed}: {activity}"
            if has_tools:
                record.tool_trace.append(record.last_activity)
                if len(record.tool_trace) > 100:
                    record.tool_trace = record.tool_trace[-100:]
        if thinking:
            record.last_thinking = thinking
        if text:
            record.last_assistant_text = text
            record.progress_notes.append(text)
            if len(record.progress_notes) > 40:
                record.progress_notes = record.progress_notes[-40:]
        if record.progress_file:
            try:
                append_progress_entry(
                    Path(record.progress_file),
                    turn=record.turns_completed,
                    activity=activity or "assistant",
                    text=text,
                    thinking=thinking,
                )
            except OSError:
                pass
        _emit_task_event(
            record,
            {
                "kind": "turn",
                "turn": record.turns_completed,
                "activity": activity or "assistant",
                "thinking": thinking,
                "text": text,
                "tools": tools,
            },
        )
        _write_task_meta(record)
    elif etype == "result":
        record.in_tool_call = False
        if isinstance(obj.get("num_turns"), int):
            record.turns_completed = obj["num_turns"]
        res_text = obj.get("result")
        if isinstance(res_text, str):
            record.result = res_text
        else:
            record.result = obj
        record.last_activity = f"finished ({obj.get('subtype', 'done')})"
        if obj.get("is_error") and not record.error:
            record.error = str(res_text or "qodercli reported error")

        duration_api_ms = obj.get("duration_api_ms")
        if isinstance(duration_api_ms, (int, float)):
            record.duration_api_ms = int(duration_api_ms)
        usage = obj.get("usage")
        if isinstance(usage, dict):
            for key, attr in (
                ("input_tokens", "reported_input_tokens"),
                ("output_tokens", "reported_output_tokens"),
            ):
                val = usage.get(key)
                if isinstance(val, (int, float)):
                    setattr(record, attr, int(val))
        _write_task_meta(record)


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

    # 2) NDJSON / stream-json lines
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
        last = events[-1]
        if isinstance(last, dict) and any(
            k in last for k in ("result", "content", "message", "output", "text")
        ):
            return last, session_id
        return events, session_id

    # 3) Plain text fallback
    return text, None


async def _read_stream_events(
    stream: asyncio.StreamReader, record: TaskRecord, raw_lines: list[str]
) -> None:
    while True:
        raw = await stream.readline()
        if not raw:
            break
        record.last_event_at = time.monotonic()
        record.last_event_ts = time.time()
        line = raw.decode("utf-8", errors="replace")
        raw_lines.append(line)
        _ingest_stream_line(record, line)


async def _read_all_stderr(stream: asyncio.StreamReader, record: TaskRecord | None = None) -> str:
    chunks: list[str] = []
    while True:
        raw = await stream.readline()
        if not raw:
            break
        if record is not None:
            record.last_event_at = time.monotonic()
            record.last_event_ts = time.time()
        chunks.append(raw.decode("utf-8", errors="replace"))
    return "".join(chunks).strip()


def _send_proc_group_signal(proc: asyncio.subprocess.Process, sig: int) -> None:
    if proc.returncode is not None:
        return
    if hasattr(os, "killpg"):
        try:
            os.killpg(proc.pid, sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
    try:
        proc.send_signal(sig)
    except (ProcessLookupError, OSError):
        pass


async def _terminate_process_gracefully(
    proc: asyncio.subprocess.Process,
    *,
    grace_sigint_seconds: float = 5.0,
    grace_sigterm_seconds: float = 5.0,
) -> str:
    """Terminate subprocess group cleanly: SIGINT -> SIGTERM -> SIGKILL."""
    if proc.returncode is not None:
        return "exited"

    for sig, grace, label in (
        (signal.SIGINT, grace_sigint_seconds, "sigint"),
        (signal.SIGTERM, grace_sigterm_seconds, "sigterm"),
    ):
        _send_proc_group_signal(proc, sig)
        if grace > 0:
            try:
                await asyncio.wait_for(proc.wait(), timeout=grace)
                return label
            except asyncio.TimeoutError:
                pass
        elif proc.returncode is not None:
            return label

    _send_proc_group_signal(proc, signal.SIGKILL)
    try:
        await asyncio.wait_for(proc.wait(), timeout=5.0)
    except asyncio.TimeoutError:
        try:
            proc.kill()
            await proc.wait()
        except ProcessLookupError:
            pass
    return "sigkill"


async def _execute_task(
    record: TaskRecord,
    *,
    reasoning_effort: str | None,
    permission_mode: str,
    resume_session_id: str | None,
    append_system_prompt: str | None,
    timeout_seconds: int | float | None = None,
    idle_timeout_seconds: int | float | None = None,
    max_diff_chars: int = 25000,
    strict_mcp_config: bool = True,
    grace_sigint_seconds: float = 5.0,
    grace_sigterm_seconds: float = 5.0,
    label: str | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> None:
    effective_effort = _resolve_reasoning_effort(reasoning_effort)
    effective_idle = (
        float(idle_timeout_seconds)
        if idle_timeout_seconds is not None
        else float(_resolve_idle_timeout(None))
    )
    effective_max = (
        float(timeout_seconds)
        if timeout_seconds is not None
        else float(_resolve_max_runtime(None))
    )
    record.reasoning_effort = effective_effort
    record.idle_timeout_seconds = int(effective_idle)
    record.max_runtime_seconds = int(effective_max)
    if label:
        record.label = label
    if on_event is not None:
        record._on_event = on_event

    if not record.job_dir:
        job_dir = get_job_dir(record.task_id)
        record.job_dir = str(job_dir)
        record.progress_file = str(job_dir / "progress.md")
        record.events_file = str(job_dir / "events.jsonl")
        record.result_file = str(job_dir / "result.json")
    elif not record.events_file:
        record.events_file = str(Path(record.job_dir) / "events.jsonl")

    if record.progress_file:
        try:
            init_progress_log(
                Path(record.progress_file),
                task_id=record.task_id,
                model=record.model,
                reasoning_effort=effective_effort,
                exec_cwd=record.exec_cwd,
                prompt=record.prompt,
            )
        except OSError:
            pass

    _emit_task_event(
        record,
        {
            "kind": "start",
            "model": record.model,
            "reasoning_effort": effective_effort,
            "progress_file": record.progress_file,
        },
    )

    cmd = _build_qoder_command(
        record.prompt,
        record.exec_cwd,
        model=record.model,
        reasoning_effort=effective_effort,
        permission_mode=permission_mode,
        resume_session_id=resume_session_id,
        append_system_prompt=append_system_prompt,
        strict_mcp_config=strict_mcp_config,
        output_format="stream-json",
    )

    raw_stdout_lines: list[str] = []
    start_mono = time.monotonic()
    record.last_event_at = start_mono
    record.last_event_ts = time.time()

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=record.exec_cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
            limit=10 * 1024 * 1024,  # 10 MiB line buffer for large stream-json events
        )
        record._proc = proc
        _write_task_meta(record)
        assert proc.stdout is not None and proc.stderr is not None

        stdout_reader = asyncio.create_task(
            _read_stream_events(proc.stdout, record, raw_stdout_lines)
        )
        stderr_reader = asyncio.create_task(_read_all_stderr(proc.stderr, record))

        async def _wait_all() -> tuple[Any, ...]:
            return await asyncio.gather(stdout_reader, stderr_reader, proc.wait())

        wait_task = asyncio.create_task(_wait_all())

        # Activity-based watchdog + optional overall max runtime safety ceiling
        timeout_triggered: str | None = None
        candidates = [v for v in (effective_idle, effective_max) if v > 0]
        poll_interval = min(1.0, max(0.05, min(candidates) / 5.0)) if candidates else 1.0

        while not wait_task.done():
            now = time.monotonic()
            if effective_idle > 0 and (now - record.last_event_at) >= effective_idle:
                timeout_triggered = "idle_timeout"
                break
            if effective_max > 0 and (now - start_mono) >= effective_max:
                timeout_triggered = "max_runtime"
                break
            try:
                await asyncio.wait_for(asyncio.shield(wait_task), timeout=poll_interval)
            except asyncio.TimeoutError:
                continue

        if timeout_triggered is None:
            await wait_task
            record.exit_code = proc.returncode
            record.stderr = stderr_reader.result()
            if record.result is None:
                if record.last_assistant_text:
                    record.result = record.last_assistant_text
                else:
                    parsed, sid = _parse_qoder_output("".join(raw_stdout_lines))
                    record.result = parsed
                    if sid and not record.session_id:
                        record.session_id = sid
            record.status = "completed" if proc.returncode == 0 else "failed"
            if proc.returncode != 0 and not record.error:
                record.error = f"qodercli exited with code {proc.returncode}"
        else:
            record.timeout_reason = timeout_triggered
            # Gracefully interrupt process group while keeping readers alive to capture flushed events
            record.termination_method = await _terminate_process_gracefully(
                proc,
                grace_sigint_seconds=grace_sigint_seconds,
                grace_sigterm_seconds=grace_sigterm_seconds,
            )
            try:
                await asyncio.wait_for(wait_task, timeout=2.0)
            except (asyncio.TimeoutError, Exception):
                for t in (stdout_reader, stderr_reader, wait_task):
                    if not t.done():
                        t.cancel()
                await asyncio.gather(stdout_reader, stderr_reader, wait_task, return_exceptions=True)

            if stderr_reader.done() and not stderr_reader.cancelled():
                try:
                    record.stderr = stderr_reader.result()
                except Exception:
                    pass

            record.exit_code = proc.returncode if proc.returncode is not None else -1
            record.status = "timeout"
            if timeout_triggered == "idle_timeout":
                record.error = (
                    f"qodercli stalled with no activity for {effective_idle:g}s "
                    f"(turns_completed={record.turns_completed}, last_activity={record.last_activity}, "
                    f"stop={record.termination_method})"
                )
            else:
                record.error = (
                    f"qodercli reached max runtime of {effective_max:g}s "
                    f"(turns_completed={record.turns_completed}, last_activity={record.last_activity}, "
                    f"stop={record.termination_method})"
                )
    except asyncio.CancelledError:
        if record._proc and record._proc.returncode is None:
            record.termination_method = await _terminate_process_gracefully(
                record._proc,
                grace_sigint_seconds=min(grace_sigint_seconds, 2.0),
                grace_sigterm_seconds=min(grace_sigterm_seconds, 2.0),
            )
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
        if record.progress_file:
            try:
                append_progress_footer(
                    Path(record.progress_file),
                    status=record.status,
                    duration_seconds=round(
                        (record.finished_at or time.time()) - record.started_at, 2
                    ),
                    turns_completed=record.turns_completed,
                    error=record.error,
                )
            except OSError:
                pass
        _emit_task_event(
            record,
            {
                "kind": "done",
                "status": record.status,
                "turns_completed": record.turns_completed,
                "progress_file": record.progress_file,
                "error": record.error,
            },
        )
        _write_task_meta(record)
        if record.result_file:
            try:
                atomic_write_json(Path(record.result_file), record.to_full_dict())
            except OSError:
                pass
        try:
            record_task_stats(
                {
                    "task_id": record.task_id,
                    "status": record.status,
                    "model": record.model,
                    "reasoning_effort": record.reasoning_effort,
                    "turns_completed": record.turns_completed,
                    "last_activity": record.last_activity,
                    "error": record.error,
                    "duration_seconds": round(
                        (record.finished_at or time.time()) - record.started_at, 2
                    ),
                    "duration_api_ms": record.duration_api_ms,
                    "reported_input_tokens": record.reported_input_tokens,
                    "reported_output_tokens": record.reported_output_tokens,
                    "context_usage_ratio": record.context_usage_ratio,
                    "estimated_prompt_tokens": estimate_tokens(record.prompt),
                    "estimated_output_tokens": estimate_tokens(_output_text(record)),
                }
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
    task_id: str | None = None,
) -> TaskRecord:
    cwd_path = Path(cwd).expanduser().resolve()
    if not cwd_path.is_dir():
        raise ValueError(f"Working directory does not exist: {cwd_path}")

    resolved_task_id = task_id or f"q-{uuid.uuid4().hex[:8]}"
    exec_cwd = str(cwd_path)
    worktree_path: str | None = None
    branch: str | None = None

    if use_worktree:
        repo_root = await _get_git_toplevel(str(cwd_path))
        if repo_root:
            worktree_path, branch = await _create_worktree(
                repo_root, resolved_task_id, worktree_name=worktree_name
            )
            exec_cwd = worktree_path

    effective_model = _resolve_model(model)
    job_dir = get_job_dir(resolved_task_id)
    record = TaskRecord(
        task_id=resolved_task_id,
        prompt=prompt,
        repo_dir=str(cwd_path),
        exec_cwd=exec_cwd,
        worktree_path=worktree_path,
        branch=branch,
        model=effective_model,
        job_dir=str(job_dir),
        progress_file=str(job_dir / "progress.md"),
        events_file=str(job_dir / "events.jsonl"),
        result_file=str(job_dir / "result.json"),
    )
    _TASKS[resolved_task_id] = record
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
        "default_model": _resolve_model(None),
        "default_reasoning_effort": _resolve_reasoning_effort(None),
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
                f"Task is still running in the background after waiting {capped_wait}s "
                f"(turns={record.turns_completed}, last={record.last_activity}). "
                f"Call wait_qoder_task(task_id='{record.task_id}') to keep waiting."
            )
            return summary
        except asyncio.CancelledError:
            if not bg.cancelled():
                raise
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
    timeout_seconds: int = DEFAULT_MAX_RUNTIME_SECONDS,
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS,
    wait_seconds: int = 120,
    max_diff_chars: int = 20000,
) -> dict[str, Any]:
    """Run a coding task via qodercli and return structured output + git diff.

    Uses an activity-based idle watchdog (`idle_timeout_seconds`, default 300s) plus a generous
    max runtime ceiling (`timeout_seconds`, default 3600s; 0 = unlimited) so active long tasks finish cleanly.
    Waits up to `wait_seconds` (capped at 150s); if still running, returns status='running' cleanly.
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
            idle_timeout_seconds=idle_timeout_seconds,
            max_diff_chars=max_diff_chars,
        )
    )
    return await _await_task_safely(record, wait_seconds)


@mcp.tool()
async def wait_qoder_task(task_id: str, wait_seconds: int = 120) -> dict[str, Any]:
    """Wait up to `wait_seconds` (max 150s) for a running Qoder task to finish and return its full result + git diff."""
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
    timeout_seconds: int = DEFAULT_MAX_RUNTIME_SECONDS,
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS,
    max_diff_chars: int = 20000,
) -> dict[str, Any]:
    """Launch a qodercli task in the background so multiple tasks can run in parallel."""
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
            idle_timeout_seconds=idle_timeout_seconds,
            max_diff_chars=max_diff_chars,
        )
    )
    return record.to_summary()


@mcp.tool()
async def run_qoder_batch(
    tasks: list[dict[str, Any]],
    cwd: str,
    concurrency: int = 4,
    model: str | None = None,
    reasoning_effort: str | None = None,
    timeout_seconds: int = DEFAULT_MAX_RUNTIME_SECONDS,
    idle_timeout_seconds: int = DEFAULT_IDLE_TIMEOUT_SECONDS,
    wait_seconds: int = 120,
    max_diff_chars: int = 20000,
) -> dict[str, Any]:
    """Run multiple qodercli tasks in parallel and wait up to wait_seconds for them.

    Each item may override `name`, `prompt`, `cwd`, `use_worktree`, `worktree_name`,
    `model`, `reasoning_effort`, `idle_timeout`, and `timeout`. Returns status='running' with a
    `next_action` hint if any task is still running after the safe wait window.
    """
    if not isinstance(tasks, list) or not tasks:
        return {"ok": False, "status": "error", "error": "tasks must be a non-empty list"}

    prepared: list[dict[str, Any]] = []
    for idx, item in enumerate(tasks):
        if not isinstance(item, dict):
            prepared.append({"name": f"task-{idx + 1}", "record": None, "error": "task item must be an object"})
            continue
        name = str(item.get("name") or item.get("worktree_name") or f"task-{idx + 1}")
        prompt = str(item.get("prompt") or "").strip()
        if not prompt:
            prepared.append({"name": name, "record": None, "error": "Empty prompt in batch item"})
            continue
        task_cwd = str(item.get("cwd") or cwd)
        use_wt = bool(item.get("use_worktree", True))
        wt_name = item.get("worktree_name")
        rec_model = item.get("model") or model
        rec_effort = item.get("reasoning_effort") or reasoning_effort
        rec_timeout = int(item.get("timeout", item.get("max_runtime", timeout_seconds)))
        rec_idle_timeout = int(item.get("idle_timeout", idle_timeout_seconds))
        rec_max_diff = int(item.get("max_diff_chars", max_diff_chars))
        try:
            record = await _prepare_task_record(
                prompt,
                task_cwd,
                use_worktree=use_wt,
                worktree_name=wt_name,
                model=rec_model,
            )
        except Exception as exc:  # noqa: BLE001 - surface per-item failure without aborting the batch
            prepared.append({"name": name, "record": None, "error": str(exc)})
            continue
        prepared.append(
            {
                "name": name,
                "record": record,
                "reasoning_effort": rec_effort,
                "timeout_seconds": rec_timeout,
                "idle_timeout_seconds": rec_idle_timeout,
                "max_diff_chars": rec_max_diff,
            }
        )

    sem = asyncio.Semaphore(max(1, concurrency))

    async def _run_with_sem(entry: dict[str, Any]) -> None:
        record = entry["record"]
        async with sem:
            await _execute_task(
                record,
                reasoning_effort=entry["reasoning_effort"],
                permission_mode="bypass_permissions",
                resume_session_id=None,
                append_system_prompt=None,
                timeout_seconds=entry["timeout_seconds"],
                idle_timeout_seconds=entry["idle_timeout_seconds"],
                max_diff_chars=entry["max_diff_chars"],
            )

    for entry in prepared:
        record = entry.get("record")
        if record is not None:
            record._bg_task = asyncio.create_task(_run_with_sem(entry))

    entries = prepared

    bg_tasks = [e["record"]._bg_task for e in entries if e.get("record") and e["record"]._bg_task]
    if bg_tasks:
        capped_wait = max(1, min(wait_seconds, MAX_SAFE_WAIT_SECONDS))
        gathered = asyncio.gather(*bg_tasks, return_exceptions=True)
        try:
            await asyncio.wait_for(asyncio.shield(gathered), timeout=capped_wait)
        except asyncio.TimeoutError:
            pass

    results: list[dict[str, Any]] = []
    task_ids: list[str] = []
    completed = 0
    running = 0
    failed = 0
    for e in entries:
        record = e.get("record")
        if record is None:
            failed += 1
            results.append({"name": e["name"], "status": "failed", "error": e.get("error")})
            continue
        task_ids.append(record.task_id)
        summary = record.to_summary()
        summary["name"] = e["name"]
        results.append(summary)
        if record.status == "completed":
            completed += 1
        elif record.status == "running":
            running += 1
        else:
            failed += 1

    if running:
        status = "running"
    elif failed:
        status = "partial"
    else:
        status = "completed"

    result: dict[str, Any] = {
        "ok": status == "completed",
        "status": status,
        "total": len(entries),
        "completed": completed,
        "task_ids": task_ids,
        "results": results,
    }
    if running:
        running_ids = [
            e["record"].task_id
            for e in entries
            if e.get("record") and e["record"].status == "running"
        ]
        result["next_action"] = (
            f"{len(running_ids)} task(s) still running in the background. "
            f"Call wait_qoder_task(task_id=<id>) for each of: {', '.join(running_ids)}"
        )
    return result


@mcp.tool()
async def get_qoder_task(task_id: str) -> dict[str, Any]:
    """Get the current status (including live turns/activity) or full result of a Qoder task."""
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
    """Remove a git worktree created for a Qoder task (and optionally delete its branch)."""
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
    """Commit a Qoder task's worktree changes and merge its branch into the main branch."""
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
