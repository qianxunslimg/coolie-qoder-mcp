import asyncio
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ligong.cli import build_parser
from ligong.jobs import inspect_job, list_jobs, stop_job
from ligong.server import (
    DEFAULT_IDLE_TIMEOUT_SECONDS,
    DEFAULT_MAX_RUNTIME_SECONDS,
    TaskRecord,
    _await_task_safely,
    _execute_task,
    _prepare_task_record,
)
from ligong.setup import upsert_codex_mcp_toml


def _write_fake_qoder(directory: Path, name: str, script_body: str) -> Path:
    path = directory / name
    path.write_text(f"#!{sys.executable}\n{script_body}\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


class TestIdleWatchdogAndGracefulStop(unittest.IsolatedAsyncioTestCase):
    async def test_active_task_survives_beyond_idle_timeout(self) -> None:
        """A task emitting regular turns must NOT be killed even when total time > idle_timeout."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            runs_dir = tmp / "runs"
            work_dir = tmp / "work"
            work_dir.mkdir()
            fake = _write_fake_qoder(
                tmp,
                "fake_active.py",
                """
import json, time
print(json.dumps({"type": "system", "subtype": "init", "session_id": "sess-active"}), flush=True)
for i in range(1, 5):
    time.sleep(0.18)
    print(json.dumps({
        "type": "assistant",
        "message": {"content": [{"type": "text", "text": f"Step {i} done"}]}
    }), flush=True)
print(json.dumps({"type": "result", "subtype": "success", "num_turns": 4, "result": "ALL 4 STEPS OK", "session_id": "sess-active"}), flush=True)
""",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "QODERCLI_BIN": str(fake),
                    "LIGONG_RUNS_DIR": str(runs_dir),
                    "LIGONG_STATS_FILE": str(tmp / "stats.jsonl"),
                },
            ):
                rec = await _prepare_task_record(
                    "Do 4 steps", str(work_dir), use_worktree=False, worktree_name=None, model="TestModel"
                )
                await _execute_task(
                    rec,
                    reasoning_effort="max",
                    permission_mode="bypass_permissions",
                    resume_session_id=None,
                    append_system_prompt=None,
                    timeout_seconds=0,  # unlimited wall-clock
                    idle_timeout_seconds=0.45,  # total runtime ~0.75s > 0.45s!
                    max_diff_chars=5000,
                    grace_sigint_seconds=0.3,
                    grace_sigterm_seconds=0.3,
                )
                self.assertEqual(rec.status, "completed")
                self.assertEqual(rec.turns_completed, 4)
                self.assertEqual(rec.result, "ALL 4 STEPS OK")
                full = rec.to_full_dict()
                self.assertTrue(Path(full["progress_file"]).exists())
                self.assertIn("Step 1 done", Path(full["progress_file"]).read_text(encoding="utf-8"))
                self.assertTrue(Path(full["result_file"]).exists())

    async def test_stalled_mid_tool_triggers_idle_watchdog_graceful_sigint_and_safe_handoff(self) -> None:
        """Stalling inside a tool_use must gracefully stop, preserve ALL notes, and avoid broken -r."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            runs_dir = tmp / "runs"
            work_dir = tmp / "work"
            work_dir.mkdir()
            fake = _write_fake_qoder(
                tmp,
                "fake_stall_tool.py",
                """
import json, signal, sys, time
def on_sigint(signum, frame):
    sys.exit(130)
signal.signal(signal.SIGINT, on_sigint)
print(json.dumps({"type": "system", "subtype": "init", "session_id": "sess-midtool"}), flush=True)
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Finding alpha verified."}]}}), flush=True)
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Finding beta verified."}]}}), flush=True)
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "grep -r huge ."}}]}}), flush=True)
time.sleep(30)
""",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "QODERCLI_BIN": str(fake),
                    "LIGONG_RUNS_DIR": str(runs_dir),
                    "LIGONG_STATS_FILE": str(tmp / "stats.jsonl"),
                },
            ):
                rec = await _prepare_task_record(
                    "Audit files", str(work_dir), use_worktree=False, worktree_name=None, model="TestModel"
                )
                await _execute_task(
                    rec,
                    reasoning_effort="max",
                    permission_mode="bypass_permissions",
                    resume_session_id=None,
                    append_system_prompt=None,
                    timeout_seconds=60,
                    idle_timeout_seconds=0.35,
                    max_diff_chars=5000,
                    grace_sigint_seconds=1.0,
                    grace_sigterm_seconds=0.5,
                )
                self.assertEqual(rec.status, "timeout")
                self.assertEqual(rec.timeout_reason, "idle_timeout")
                self.assertEqual(rec.termination_method, "sigint")
                self.assertTrue(rec.in_tool_call)
                full = rec.to_full_dict()
                self.assertFalse(full["session_resumable"])
                self.assertIn("Finding alpha verified.", full["partial_text"])
                self.assertIn("Finding beta verified.", full["partial_text"])
                self.assertNotIn("-r sess-midtool", full["resume_hint"])
                self.assertIn("progress.md", full["resume_hint"])
                self.assertTrue(len(full["tool_trace_tail"]) == 1)

    async def test_stalled_between_turns_after_tool_result_is_resumable(self) -> None:
        """If tool_result returned and SIGINT exited cleanly, session_resumable is True with -r hint."""
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            runs_dir = tmp / "runs"
            work_dir = tmp / "work"
            work_dir.mkdir()
            fake = _write_fake_qoder(
                tmp,
                "fake_stall_clean.py",
                """
import json, signal, sys, time
signal.signal(signal.SIGINT, lambda s, f: sys.exit(0))
print(json.dumps({"type": "system", "subtype": "init", "session_id": "sess-clean"}), flush=True)
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "tool_use", "name": "Read", "input": {"file_path": "a.py"}}]}}), flush=True)
print(json.dumps({"type": "user", "message": {"content": [{"type": "tool_result", "content": "ok"}]}}), flush=True)
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Ready to summarize"}]}}), flush=True)
time.sleep(30)
""",
            )
            with mock.patch.dict(
                os.environ,
                {
                    "QODERCLI_BIN": str(fake),
                    "LIGONG_RUNS_DIR": str(runs_dir),
                    "LIGONG_STATS_FILE": str(tmp / "stats.jsonl"),
                },
            ):
                rec = await _prepare_task_record(
                    "Review", str(work_dir), use_worktree=False, worktree_name=None, model="TestModel"
                )
                await _execute_task(
                    rec,
                    reasoning_effort="max",
                    permission_mode="bypass_permissions",
                    resume_session_id=None,
                    append_system_prompt=None,
                    timeout_seconds=60,
                    idle_timeout_seconds=0.35,
                    max_diff_chars=5000,
                    grace_sigint_seconds=1.0,
                    grace_sigterm_seconds=0.5,
                )
                self.assertEqual(rec.status, "timeout")
                self.assertFalse(rec.in_tool_call)
                full = rec.to_full_dict()
                self.assertTrue(full["session_resumable"])
                self.assertIn("-r sess-clean", full["resume_hint"])

    async def test_await_task_safely_handles_cancelled_bg_task(self) -> None:
        rec = TaskRecord(task_id="q-cancel", prompt="p", repo_dir="/tmp", exec_cwd="/tmp")

        async def _never() -> None:
            await asyncio.sleep(60)

        rec._bg_task = asyncio.create_task(_never())
        rec._bg_task.cancel()
        rec.status = "cancelled"
        out = await _await_task_safely(rec, 1)
        self.assertEqual(out["status"], "cancelled")


class TestDetachedJobsAndFixes(unittest.TestCase):
    def test_cli_defaults_and_detached_subcommands_parser(self) -> None:
        parser = build_parser()
        run_args = parser.parse_args(["run", "--cwd", "/tmp", "hello"])
        self.assertEqual(run_args.idle_timeout, DEFAULT_IDLE_TIMEOUT_SECONDS)
        self.assertEqual(run_args.timeout, DEFAULT_MAX_RUNTIME_SECONDS)

        start_args = parser.parse_args(["start", "--cwd", "/tmp", "--no-worktree", "long job"])
        self.assertEqual(start_args.command, "start")
        self.assertTrue(start_args.no_worktree)

        wait_args = parser.parse_args(["wait", "q-12345678", "--wait-seconds", "30"])
        self.assertEqual(wait_args.command, "wait")
        self.assertEqual(wait_args.task_id, "q-12345678")
        self.assertEqual(wait_args.wait_seconds, 30)

        self.assertEqual(parser.parse_args(["status", "q-12345678"]).command, "status")
        self.assertEqual(parser.parse_args(["jobs", "--limit", "5"]).limit, 5)
        self.assertEqual(parser.parse_args(["stop", "q-12345678"]).command, "stop")
        watch_args = parser.parse_args(["watch", "--no-follow"])
        self.assertEqual(watch_args.command, "watch")
        self.assertIsNone(watch_args.task_id)
        self.assertTrue(watch_args.no_follow)
        quiet_run = parser.parse_args(["run", "--cwd", "/tmp", "-q", "hi"])
        self.assertTrue(quiet_run.quiet)

    def test_thinking_stream_stderr_heartbeat_quiet_and_watch(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            runs_dir = tmp / "runs"
            work_dir = tmp / "work"
            work_dir.mkdir()
            fake = _write_fake_qoder(
                tmp,
                "fake_thinking.py",
                """
import json
print(json.dumps({"type": "system", "subtype": "init", "session_id": "sess-think"}), flush=True)
print(json.dumps({
    "type": "assistant",
    "message": {
        "content": [
            {"type": "thinking", "thinking": "Inspecting module entry point first"},
            {"type": "tool_use", "name": "Read", "input": {"file_path": "src/app.py"}}
        ]
    }
}), flush=True)
print(json.dumps({
    "type": "assistant",
    "message": {
        "reasoning_content": "Everything looks consistent now",
        "content": [{"type": "text", "text": "Summary complete"}]
    }
}), flush=True)
print(json.dumps({"type": "result", "subtype": "success", "num_turns": 2, "result": "DONE", "session_id": "sess-think"}), flush=True)
""",
            )
            env = os.environ.copy()
            env["QODERCLI_BIN"] = str(fake)
            env["LIGONG_RUNS_DIR"] = str(runs_dir)
            env["LIGONG_STATS_FILE"] = str(tmp / "stats.jsonl")

            # 1) Normal run: pure JSON on stdout, live 1-line heartbeats on stderr
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ligong.cli",
                    "run",
                    "--cwd",
                    str(work_dir),
                    "--no-worktree",
                    "Analyze app",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(data["status"], "completed")
            self.assertIn("💭 Inspecting module entry point first", proc.stderr)
            self.assertIn("🔧 Read(src/app.py)", proc.stderr)
            self.assertIn("💭 Everything looks consistent now", proc.stderr)
            self.assertIn("✅ completed", proc.stderr)

            progress_md = Path(data["progress_file"]).read_text(encoding="utf-8")
            self.assertIn("Thinking", progress_md)
            self.assertIn("Inspecting module entry point first", progress_md)
            self.assertIn("Everything looks consistent now", progress_md)

            # 2) ligong watch replays the latest finished run cleanly
            watch_proc = subprocess.run(
                [sys.executable, "-m", "ligong.cli", "watch", "--no-follow"],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("Inspecting module entry point first", watch_proc.stdout)
            self.assertIn("Read(src/app.py)", watch_proc.stdout)
            self.assertIn("✅ completed", watch_proc.stdout)

            # 3) --quiet suppresses stderr heartbeats completely
            quiet_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ligong.cli",
                    "run",
                    "--cwd",
                    str(work_dir),
                    "--no-worktree",
                    "--quiet",
                    "Analyze quietly",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(json.loads(quiet_proc.stdout)["status"], "completed")
            self.assertEqual(quiet_proc.stderr.strip(), "")

    def test_detached_start_wait_status_jobs_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            runs_dir = tmp / "runs"
            work_dir = tmp / "work"
            work_dir.mkdir()
            fake = _write_fake_qoder(
                tmp,
                "fake_detached.py",
                """
import json, time
print(json.dumps({"type": "system", "subtype": "init", "session_id": "sess-bg"}), flush=True)
time.sleep(0.2)
print(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "Detached work done"}]}}), flush=True)
print(json.dumps({"type": "result", "subtype": "success", "num_turns": 1, "result": "BG SUCCESS", "session_id": "sess-bg"}), flush=True)
""",
            )
            env = os.environ.copy()
            env["QODERCLI_BIN"] = str(fake)
            env["LIGONG_RUNS_DIR"] = str(runs_dir)
            env["LIGONG_STATS_FILE"] = str(tmp / "stats.jsonl")

            start_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ligong.cli",
                    "start",
                    "--cwd",
                    str(work_dir),
                    "--no-worktree",
                    "Run detached job",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            started = json.loads(start_proc.stdout)
            self.assertTrue(started["ok"])
            task_id = started["task_id"]

            wait_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ligong.cli",
                    "wait",
                    task_id,
                    "--poll-interval",
                    "0.1",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            waited = json.loads(wait_proc.stdout)
            self.assertEqual(waited["status"], "completed")
            self.assertEqual(waited["result"], "BG SUCCESS")

            inspected = inspect_job(task_id, runs_dir=runs_dir)
            self.assertTrue(inspected["ok"])
            self.assertEqual(inspected["result"], "BG SUCCESS")

            listed = list_jobs(limit=10, runs_dir=runs_dir)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["task_id"], task_id)

    def test_detached_stop_gracefully_terminates_hanging_worker(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            runs_dir = tmp / "runs"
            work_dir = tmp / "work"
            work_dir.mkdir()
            fake = _write_fake_qoder(
                tmp,
                "fake_hang.py",
                """
import json, signal, sys, time
signal.signal(signal.SIGINT, lambda s, f: sys.exit(130))
print(json.dumps({"type": "system", "subtype": "init", "session_id": "sess-hang"}), flush=True)
time.sleep(60)
""",
            )
            env = os.environ.copy()
            env["QODERCLI_BIN"] = str(fake)
            env["LIGONG_RUNS_DIR"] = str(runs_dir)
            env["LIGONG_STATS_FILE"] = str(tmp / "stats.jsonl")

            start_proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ligong.cli",
                    "start",
                    "--cwd",
                    str(work_dir),
                    "--no-worktree",
                    "Hang",
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            task_id = json.loads(start_proc.stdout)["task_id"]
            stopped = stop_job(task_id, runs_dir=runs_dir, grace_seconds=2.0)
            self.assertTrue(stopped["ok"])
            self.assertIn(stopped["status"], ("stopped", "killed", "cancelled"))

    def test_batch_handles_non_dict_items_gracefully(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            tasks_file = tmp / "bad.json"
            tasks_file.write_text(json.dumps(["not-a-dict"]), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "ligong.cli",
                    "batch",
                    "--cwd",
                    str(tmp),
                    "--tasks-file",
                    str(tasks_file),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 1)
            out = json.loads(proc.stdout)
            self.assertFalse(out["ok"])
            self.assertEqual(out["results"][0]["status"], "failed")
            self.assertIn("JSON object", out["results"][0]["error"])

    def test_toml_string_escaping(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "config.toml"
            res = upsert_codex_mcp_toml(
                cfg, r'C:\bin\ligong-"mcp"', "/bin/qoder", "Qwen4-Max", "max"
            )
            self.assertEqual(res["action"], "inserted")
            content = cfg.read_text(encoding="utf-8")
            self.assertIn(r'command = "C:\\bin\\ligong-\"mcp\""', content)


if __name__ == "__main__":
    unittest.main()
