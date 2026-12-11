from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any

DEFAULT_RUNS_DIR = Path.home() / ".cache" / "ligong" / "runs"


def get_runs_dir(runs_dir: Path | None = None) -> Path:
    if runs_dir is not None:
        return Path(runs_dir)
    env = os.environ.get("LIGONG_RUNS_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    return DEFAULT_RUNS_DIR


def get_job_dir(task_id: str, runs_dir: Path | None = None) -> Path:
    return get_runs_dir(runs_dir) / task_id


def atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def init_progress_log(
    progress_path: Path,
    *,
    task_id: str,
    model: str | None,
    reasoning_effort: str | None,
    exec_cwd: str,
    prompt: str,
) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# Ligong Run `{task_id}`\n\n"
        f"- **Model**: `{model or 'default'}` (`{reasoning_effort or 'default'}`)\n"
        f"- **Working dir**: `{exec_cwd}`\n"
        f"- **Started**: {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        f"## Prompt\n\n{prompt[:2000]}\n\n"
        f"## Live Progress\n\n"
    )
    progress_path.write_text(header, encoding="utf-8")


def append_progress_entry(
    progress_path: Path,
    *,
    turn: int,
    activity: str,
    text: str | None = None,
) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%H:%M:%S")
    lines = [f"### Turn {turn} ({ts}) — `{activity}`\n"]
    if text and text.strip():
        lines.append(f"\n{text.strip()}\n")
    lines.append("\n")
    with progress_path.open("a", encoding="utf-8") as fh:
        fh.write("".join(lines))


def append_progress_footer(
    progress_path: Path,
    *,
    status: str,
    duration_seconds: float,
    turns_completed: int,
    error: str | None = None,
) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%H:%M:%S")
    lines = [
        f"---\n\n**Finished ({ts})**: status=`{status}`, "
        f"turns=`{turns_completed}`, duration=`{duration_seconds}s`\n"
    ]
    if error:
        lines.append(f"\n**Error**: {error}\n")
    with progress_path.open("a", encoding="utf-8") as fh:
        fh.write("".join(lines))


def is_pid_alive(pid: int | None) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def read_job_meta(task_id: str, runs_dir: Path | None = None) -> dict[str, Any] | None:
    meta_path = get_job_dir(task_id, runs_dir) / "meta.json"
    if not meta_path.exists():
        return None
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def read_job_result(task_id: str, runs_dir: Path | None = None) -> dict[str, Any] | None:
    result_path = get_job_dir(task_id, runs_dir) / "result.json"
    if not result_path.exists():
        return None
    try:
        data = json.loads(result_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def read_progress_tail(progress_path: Path, max_chars: int = 2000) -> str:
    if not progress_path.exists():
        return ""
    try:
        text = progress_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    if len(text) <= max_chars:
        return text.strip()
    return "...\n" + text[-max_chars:].strip()


def inspect_job(task_id: str, runs_dir: Path | None = None) -> dict[str, Any]:
    job_dir = get_job_dir(task_id, runs_dir)
    result = read_job_result(task_id, runs_dir)
    meta = read_job_meta(task_id, runs_dir)
    if result is None and meta is None:
        return {"ok": False, "error": f"Unknown job task_id: {task_id}"}

    if result is not None:
        out = dict(result)
        out["ok"] = out.get("status") == "completed"
        out.setdefault("job_dir", str(job_dir))
        return out

    assert meta is not None
    now = time.time()
    pid = meta.get("worker_pid") or meta.get("pid")
    alive = is_pid_alive(pid)
    status = meta.get("status", "running")
    if status == "running" and pid and not alive:
        status = "crashed"

    started_at = float(meta.get("started_at") or now)
    last_event_ts = float(meta.get("last_event_ts") or started_at)
    progress_file = Path(meta.get("progress_file") or (job_dir / "progress.md"))

    out = dict(meta)
    out["ok"] = status in ("running", "completed")
    out["status"] = status
    out["pid_alive"] = alive
    out["elapsed_seconds"] = round(max(0.0, now - started_at), 2)
    out["idle_seconds"] = round(max(0.0, now - last_event_ts), 2)
    out["progress_tail"] = read_progress_tail(progress_file, max_chars=1500)
    if status == "running":
        out["next_action"] = f"Run `ligong wait {task_id}` to block until completion."
    elif status == "crashed":
        out["error"] = (
            f"Detached worker process (pid={pid}) exited unexpectedly before writing result.json. "
            f"Inspect progress_file: {progress_file}"
        )
    return out


def list_jobs(limit: int = 20, runs_dir: Path | None = None) -> list[dict[str, Any]]:
    root = get_runs_dir(runs_dir)
    if not root.is_dir():
        return []
    entries: list[tuple[float, dict[str, Any]]] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        meta = read_job_meta(child.name, runs_dir)
        result = read_job_result(child.name, runs_dir)
        if not meta and not result:
            continue
        ts = 0.0
        if meta and isinstance(meta.get("started_at"), (int, float)):
            ts = float(meta["started_at"])
        else:
            try:
                ts = child.stat().st_mtime
            except OSError:
                ts = 0.0
        if result is not None:
            summary = {
                "task_id": result.get("task_id", child.name),
                "status": result.get("status"),
                "model": result.get("model"),
                "turns_completed": result.get("turns_completed", 0),
                "duration_seconds": result.get("duration_seconds", 0.0),
                "last_activity": result.get("last_activity"),
                "progress_file": result.get("progress_file") or str(child / "progress.md"),
                "job_dir": str(child),
            }
        else:
            assert meta is not None
            pid = meta.get("worker_pid") or meta.get("pid")
            alive = is_pid_alive(pid)
            status = meta.get("status", "running")
            if status == "running" and pid and not alive:
                status = "crashed"
            started_at = float(meta.get("started_at") or time.time())
            summary = {
                "task_id": meta.get("task_id", child.name),
                "status": status,
                "model": meta.get("model"),
                "turns_completed": meta.get("turns_completed", 0),
                "duration_seconds": round(max(0.0, time.time() - started_at), 2),
                "last_activity": meta.get("last_activity"),
                "progress_file": meta.get("progress_file") or str(child / "progress.md"),
                "job_dir": str(child),
            }
        entries.append((ts, summary))

    entries.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in entries[: max(1, limit)]]


def stop_job(task_id: str, runs_dir: Path | None = None, grace_seconds: float = 5.0) -> dict[str, Any]:
    meta = read_job_meta(task_id, runs_dir)
    if meta is None:
        return {"ok": False, "error": f"Unknown job task_id: {task_id}"}
    result = read_job_result(task_id, runs_dir)
    if result is not None:
        return {
            "ok": True,
            "task_id": task_id,
            "status": result.get("status"),
            "message": "Job has already finished.",
        }

    pid = meta.get("worker_pid") or meta.get("pid")
    if not isinstance(pid, int) or pid <= 0 or not is_pid_alive(pid):
        return {
            "ok": True,
            "task_id": task_id,
            "status": "stopped",
            "message": "Worker process is not running.",
        }

    def _send(sig: int) -> None:
        try:
            os.killpg(pid, sig)
        except OSError:
            try:
                os.kill(pid, sig)
            except OSError:
                pass

    for sig in (signal.SIGINT, signal.SIGTERM):
        _send(sig)
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            if not is_pid_alive(pid):
                return {
                    "ok": True,
                    "task_id": task_id,
                    "status": "stopped",
                    "signal": sig.name,
                }
            time.sleep(0.1)

    _send(signal.SIGKILL)
    return {
        "ok": True,
        "task_id": task_id,
        "status": "killed",
        "signal": "SIGKILL",
    }
