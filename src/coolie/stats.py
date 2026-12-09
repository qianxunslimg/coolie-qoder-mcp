from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

CONTEXT_WINDOW_TOKENS = 128000


def _default_stats_file() -> Path:
    return Path(
        os.environ.get(
            "COOLIE_STATS_FILE",
            str(Path.home() / ".cache" / "coolie" / "stats.jsonl"),
        )
    )


def _is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x3400 <= cp <= 0x4DBF  # CJK Unified Ideographs Extension A
        or 0x4E00 <= cp <= 0x9FFF  # CJK Unified Ideographs
        or 0x3040 <= cp <= 0x30FF  # Hiragana / Katakana
        or 0xAC00 <= cp <= 0xD7AF  # Hangul Syllables
        or 0xF900 <= cp <= 0xFAFF  # CJK Compatibility Ideographs
        or 0x20000 <= cp <= 0x2A6DF  # CJK Extension B
        or 0xFF00 <= cp <= 0xFFEF  # Fullwidth forms
    )


def estimate_tokens(text: str) -> int:
    """Rough token estimate: CJK chars * 1.2 + non-CJK chars / 4."""
    if not text:
        return 0
    cjk = 0
    other = 0
    for ch in text:
        if _is_cjk(ch):
            cjk += 1
        else:
            other += 1
    return int(round(cjk * 1.2 + other / 4))


def record_task_stats(entry: dict[str, Any], stats_file: Path | None = None) -> None:
    path = stats_file or _default_stats_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = dict(entry)
    data.setdefault("timestamp", time.time())
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n")


def load_stats(days: int | None = None, stats_file: Path | None = None) -> list[dict[str, Any]]:
    path = stats_file or _default_stats_file()
    if not path.exists():
        return []
    cutoff = time.time() - days * 86400 if days else None
    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        if cutoff is not None:
            ts = obj.get("timestamp")
            if not isinstance(ts, (int, float)) or ts < cutoff:
                continue
        entries.append(obj)
    return entries


def summarize_coolie_stats(entries: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "total_tasks": len(entries),
        "completed_tasks": 0,
        "failed_tasks": 0,
        "timeout_tasks": 0,
        "total_turns": 0,
        "total_duration_seconds": 0.0,
        "total_api_ms": 0,
        "reported_input_tokens": 0,
        "reported_output_tokens": 0,
        "estimated_prompt_tokens": 0,
        "estimated_output_tokens": 0,
        "estimated_context_tokens": 0,
        "by_model": {},
    }

    for entry in entries:
        status = entry.get("status")
        if status == "completed":
            summary["completed_tasks"] += 1
        elif status == "failed":
            summary["failed_tasks"] += 1
        elif status == "timeout":
            summary["timeout_tasks"] += 1

        turns = int(entry.get("turns_completed") or 0)
        duration = float(entry.get("duration_seconds") or 0)
        api_ms = int(entry.get("duration_api_ms") or 0)
        reported_in = int(entry.get("reported_input_tokens") or 0)
        reported_out = int(entry.get("reported_output_tokens") or 0)
        estimated_prompt = int(entry.get("estimated_prompt_tokens") or 0)
        estimated_output = int(entry.get("estimated_output_tokens") or 0)
        ratio = float(entry.get("context_usage_ratio") or 0.0)
        if ratio > 0:
            estimated_context = int(ratio * CONTEXT_WINDOW_TOKENS)
        else:
            estimated_context = estimated_prompt + estimated_output

        summary["total_turns"] += turns
        summary["total_duration_seconds"] += duration
        summary["total_api_ms"] += api_ms
        summary["reported_input_tokens"] += reported_in
        summary["reported_output_tokens"] += reported_out
        summary["estimated_prompt_tokens"] += estimated_prompt
        summary["estimated_output_tokens"] += estimated_output
        summary["estimated_context_tokens"] += estimated_context

        model = str(entry.get("model") or "unknown")
        bucket = summary["by_model"].setdefault(
            model,
            {
                "tasks": 0,
                "turns": 0,
                "duration_seconds": 0.0,
                "estimated_context_tokens": 0,
            },
        )
        bucket["tasks"] += 1
        bucket["turns"] += turns
        bucket["duration_seconds"] += duration
        bucket["estimated_context_tokens"] += estimated_context

    summary["total_duration_seconds"] = round(summary["total_duration_seconds"], 2)
    for bucket in summary["by_model"].values():
        bucket["duration_seconds"] = round(bucket["duration_seconds"], 2)
    return summary


def _to_text(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            return text
        return ""
    if isinstance(value, list):
        return "\n".join(_to_text(v) for v in value)
    return ""


def summarize_brain_transcripts(
    brain_dir: Path | None = None, days: int | None = None
) -> dict[str, Any]:
    brain_dir = brain_dir or Path.home() / ".gemini" / "antigravity" / "brain"
    summary: dict[str, Any] = {
        "conversations": 0,
        "user_messages": 0,
        "brain_turns": 0,
        "estimated_brain_input_tokens": 0,
        "estimated_brain_output_tokens": 0,
    }
    if not brain_dir.exists():
        return summary

    cutoff = time.time() - days * 86400 if days else None
    for file in brain_dir.glob("*/.system_generated/logs/transcript.jsonl"):
        try:
            if cutoff is not None and file.stat().st_mtime < cutoff:
                continue
            summary["conversations"] += 1
            with file.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"USER_INPUT"' not in line and '"PLANNER_RESPONSE"' not in line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict):
                        continue
                    etype = obj.get("type")
                    if etype == "USER_INPUT":
                        summary["user_messages"] += 1
                        summary["estimated_brain_input_tokens"] += estimate_tokens(
                            _to_text(obj.get("content"))
                        )
                    elif etype == "PLANNER_RESPONSE":
                        summary["brain_turns"] += 1
                        summary["estimated_brain_output_tokens"] += estimate_tokens(
                            _to_text(obj.get("content"))
                        ) + estimate_tokens(_to_text(obj.get("thinking")))
        except OSError:
            continue

    return summary


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def summarize_codex_sessions(
    codex_dir: Path | None = None, days: int | None = None
) -> dict[str, Any]:
    codex_dir = codex_dir or Path.home() / ".codex" / "sessions"
    summary: dict[str, Any] = {
        "sessions": 0,
        "tasks_completed": 0,
        "input_tokens": 0,
        "cached_input_tokens": 0,
        "output_tokens": 0,
        "reasoning_output_tokens": 0,
        "total_tokens": 0,
    }
    if not codex_dir.exists():
        return summary

    cutoff = time.time() - days * 86400 if days else None
    for file in codex_dir.glob("**/*.jsonl"):
        try:
            if cutoff is not None and file.stat().st_mtime < cutoff:
                continue
            summary["sessions"] += 1
            last_token_count: dict[str, Any] | None = None
            with file.open("r", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"token_count"' not in line and '"task_complete"' not in line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if not isinstance(obj, dict) or obj.get("type") != "event_msg":
                        continue
                    payload = obj.get("payload")
                    if not isinstance(payload, dict):
                        continue
                    ptype = payload.get("type")
                    if ptype == "task_complete":
                        summary["tasks_completed"] += 1
                    elif ptype == "token_count":
                        info = payload.get("info")
                        if isinstance(info, dict) and isinstance(
                            info.get("total_token_usage"), dict
                        ):
                            last_token_count = info["total_token_usage"]
            if last_token_count:
                summary["input_tokens"] += _to_int(last_token_count.get("input_tokens", 0))
                summary["cached_input_tokens"] += _to_int(
                    last_token_count.get("cached_input_tokens", 0)
                )
                summary["output_tokens"] += _to_int(last_token_count.get("output_tokens", 0))
                summary["reasoning_output_tokens"] += _to_int(
                    last_token_count.get("reasoning_output_tokens", 0)
                )
                summary["total_tokens"] += _to_int(last_token_count.get("total_tokens", 0))
        except OSError:
            continue

    return summary


def format_stats_report(
    coolie_summary: dict[str, Any],
    brain_summary: dict[str, Any] | None = None,
    codex_summary: dict[str, Any] | None = None,
) -> str:
    lines: list[str] = []
    lines.append("Coolie (qodercli) Token & Workload Telemetry")
    lines.append("=" * 62)
    lines.append(
        f"  Tasks                : {coolie_summary.get('total_tasks', 0)} "
        f"(completed={coolie_summary.get('completed_tasks', 0)}, "
        f"failed={coolie_summary.get('failed_tasks', 0)}, "
        f"timeout={coolie_summary.get('timeout_tasks', 0)})"
    )
    lines.append(f"  Turns                : {coolie_summary.get('total_turns', 0)}")
    lines.append(
        f"  Wall-clock duration  : {coolie_summary.get('total_duration_seconds', 0):.2f}s"
    )
    lines.append(f"  API time             : {coolie_summary.get('total_api_ms', 0)} ms")
    lines.append("-" * 62)
    lines.append("  Tokens")
    lines.append(
        f"    Reported input     : {coolie_summary.get('reported_input_tokens', 0):,}"
    )
    lines.append(
        f"    Reported output    : {coolie_summary.get('reported_output_tokens', 0):,}"
    )
    lines.append(
        f"    Estimated prompt   : {coolie_summary.get('estimated_prompt_tokens', 0):,}"
    )
    lines.append(
        f"    Estimated output   : {coolie_summary.get('estimated_output_tokens', 0):,}"
    )
    lines.append(
        f"    Estimated context  : {coolie_summary.get('estimated_context_tokens', 0):,}"
    )
    lines.append("-" * 62)
    by_model = coolie_summary.get("by_model") or {}
    if by_model:
        lines.append("  Per-model breakdown")
        lines.append(
            f"    {'Model':<24} {'Tasks':>6} {'Turns':>7} {'Duration':>10} {'Context':>11}"
        )
        for model, bucket in sorted(by_model.items()):
            lines.append(
                f"    {model:<24} {bucket.get('tasks', 0):>6} {bucket.get('turns', 0):>7} "
                f"{bucket.get('duration_seconds', 0):>9.2f}s "
                f"{bucket.get('estimated_context_tokens', 0):>11,}"
            )
    else:
        lines.append("  Per-model breakdown  : (no tasks recorded)")

    if brain_summary is not None:
        lines.append("=" * 62)
        lines.append("Brain (Antigravity) Transcript Comparison")
        lines.append("-" * 62)
        lines.append(f"  Conversations        : {brain_summary.get('conversations', 0)}")
        lines.append(f"  User messages        : {brain_summary.get('user_messages', 0)}")
        lines.append(f"  Brain turns          : {brain_summary.get('brain_turns', 0)}")
        lines.append(
            f"  Estimated input      : {brain_summary.get('estimated_brain_input_tokens', 0):,}"
        )
        lines.append(
            f"  Estimated output     : {brain_summary.get('estimated_brain_output_tokens', 0):,}"
        )

    if codex_summary is not None:
        lines.append("=" * 62)
        lines.append("Codex Brain (Codex CLI / VS Code) Session Telemetry")
        lines.append("-" * 62)
        lines.append(f"  Sessions              : {codex_summary.get('sessions', 0)}")
        lines.append(f"  Tasks completed       : {codex_summary.get('tasks_completed', 0)}")
        lines.append("-" * 62)
        lines.append("  Tokens (exact)")
        lines.append(f"    Total               : {codex_summary.get('total_tokens', 0):,}")
        lines.append(f"    Input               : {codex_summary.get('input_tokens', 0):,}")
        lines.append(f"    Cached input        : {codex_summary.get('cached_input_tokens', 0):,}")
        lines.append(f"    Output              : {codex_summary.get('output_tokens', 0):,}")
        lines.append(
            f"    Reasoning output    : {codex_summary.get('reasoning_output_tokens', 0):,}"
        )

    lines.append("=" * 62)
    lines.append("Note: enterprise qodercli zeroes exact billing tokens; Coolie figures are estimates, Codex tokens are exact.")
    return "\n".join(lines)
