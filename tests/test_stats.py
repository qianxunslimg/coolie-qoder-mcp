import os
import tempfile
import time
import unittest
from pathlib import Path

from ligong.cli import build_parser
from ligong.server import TaskRecord, _ingest_stream_line
from ligong.stats import (
    estimate_tokens,
    format_stats_report,
    load_stats,
    record_task_stats,
    summarize_brain_transcripts,
    summarize_codex_sessions,
    summarize_ligong_stats,
)


class TestEstimateTokens(unittest.TestCase):
    def test_empty(self) -> None:
        self.assertEqual(estimate_tokens(""), 0)

    def test_ascii(self) -> None:
        self.assertEqual(estimate_tokens("hello"), 1)  # 5 / 4 = 1.25 -> 1

    def test_cjk(self) -> None:
        self.assertEqual(estimate_tokens("你好"), 2)  # 2 * 1.2 = 2.4 -> 2

    def test_mixed(self) -> None:
        self.assertEqual(estimate_tokens("你好hello"), 4)  # 2.4 + 1.25 = 3.65 -> 4


class TestStatsLedger(unittest.TestCase):
    def test_record_and_load(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "nested" / "stats.jsonl"
            record_task_stats({"status": "completed", "turns_completed": 3}, f)
            record_task_stats({"status": "failed", "turns_completed": 1}, f)
            entries = load_stats(stats_file=f)
            self.assertEqual(len(entries), 2)
            self.assertEqual(entries[0]["status"], "completed")
            self.assertIsInstance(entries[0]["timestamp"], float)

    def test_load_stats_skips_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "stats.jsonl"
            f.write_text(
                '{"status":"completed"}\nnot-json\n{"broken": \n',
                encoding="utf-8",
            )
            entries = load_stats(stats_file=f)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["status"], "completed")

    def test_load_stats_days_filter(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "stats.jsonl"
            now = time.time()
            record_task_stats({"status": "completed", "timestamp": now - 10 * 86400}, f)
            record_task_stats({"status": "failed", "timestamp": now}, f)
            entries = load_stats(days=1, stats_file=f)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["status"], "failed")


class TestSummarizeLigongStats(unittest.TestCase):
    def test_summarize(self) -> None:
        entries = [
            {
                "status": "completed",
                "model": "m1",
                "turns_completed": 5,
                "duration_seconds": 10.0,
                "duration_api_ms": 1000,
                "reported_input_tokens": 100,
                "reported_output_tokens": 50,
                "estimated_prompt_tokens": 120,
                "estimated_output_tokens": 60,
                "context_usage_ratio": 0.5,
            },
            {
                "status": "failed",
                "model": "m1",
                "turns_completed": 2,
                "duration_seconds": 3.0,
                "duration_api_ms": 200,
                "reported_input_tokens": 10,
                "reported_output_tokens": 5,
                "estimated_prompt_tokens": 20,
                "estimated_output_tokens": 10,
                "context_usage_ratio": 0.0,
            },
            {
                "status": "timeout",
                "model": "m2",
                "turns_completed": 1,
                "duration_seconds": 1.5,
                "estimated_prompt_tokens": 30,
                "estimated_output_tokens": 0,
                "context_usage_ratio": 0.0,
            },
        ]
        s = summarize_ligong_stats(entries)
        self.assertEqual(s["total_tasks"], 3)
        self.assertEqual(s["completed_tasks"], 1)
        self.assertEqual(s["failed_tasks"], 1)
        self.assertEqual(s["timeout_tasks"], 1)
        self.assertEqual(s["total_turns"], 8)
        self.assertEqual(s["total_duration_seconds"], 14.5)
        self.assertEqual(s["total_api_ms"], 1200)
        self.assertEqual(s["reported_input_tokens"], 110)
        self.assertEqual(s["reported_output_tokens"], 55)
        self.assertEqual(s["estimated_prompt_tokens"], 170)
        self.assertEqual(s["estimated_output_tokens"], 70)
        # entry1 ratio 0.5 -> 64000; entry2 -> 30; entry3 -> 30
        self.assertEqual(s["estimated_context_tokens"], 64060)

        by_model = s["by_model"]
        self.assertEqual(by_model["m1"]["tasks"], 2)
        self.assertEqual(by_model["m1"]["turns"], 7)
        self.assertEqual(by_model["m1"]["duration_seconds"], 13.0)
        self.assertEqual(by_model["m1"]["estimated_context_tokens"], 64030)
        self.assertEqual(by_model["m2"]["tasks"], 1)
        self.assertEqual(by_model["m2"]["estimated_context_tokens"], 30)


class TestSummarizeBrainTranscripts(unittest.TestCase):
    def test_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            summary = summarize_brain_transcripts(brain_dir=Path(d) / "nope")
            self.assertEqual(summary["conversations"], 0)
            self.assertEqual(summary["user_messages"], 0)
            self.assertEqual(summary["brain_turns"], 0)
            self.assertEqual(summary["estimated_brain_input_tokens"], 0)
            self.assertEqual(summary["estimated_brain_output_tokens"], 0)

    def test_parse(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            brain = Path(d) / "brain"
            log_dir = brain / "conv1" / ".system_generated" / "logs"
            log_dir.mkdir(parents=True)
            tf = log_dir / "transcript.jsonl"
            tf.write_text(
                '{"type":"USER_INPUT","content":"hello"}\n'
                '{"type":"PLANNER_RESPONSE","content":"done","thinking":"yes"}\n'
                '{"type":"USER_INPUT","content":"你好"}\n'
                '{"type":"PLANNER_RESPONSE","content":"four","thinking":"ab"}\n'
                "malformed\n",
                encoding="utf-8",
            )
            summary = summarize_brain_transcripts(brain_dir=brain)
            self.assertEqual(summary["conversations"], 1)
            self.assertEqual(summary["user_messages"], 2)
            self.assertEqual(summary["brain_turns"], 2)
            expected_input = estimate_tokens("hello") + estimate_tokens("你好")
            expected_output = (
                estimate_tokens("done")
                + estimate_tokens("yes")
                + estimate_tokens("four")
                + estimate_tokens("ab")
            )
            self.assertEqual(summary["estimated_brain_input_tokens"], expected_input)
            self.assertEqual(summary["estimated_brain_output_tokens"], expected_output)

    def test_days_filter(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            brain = Path(d) / "brain"
            old_dir = brain / "old" / ".system_generated" / "logs"
            new_dir = brain / "new" / ".system_generated" / "logs"
            old_dir.mkdir(parents=True)
            new_dir.mkdir(parents=True)
            old_file = old_dir / "transcript.jsonl"
            new_file = new_dir / "transcript.jsonl"
            old_file.write_text('{"type":"USER_INPUT","content":"x"}', encoding="utf-8")
            new_file.write_text('{"type":"USER_INPUT","content":"y"}', encoding="utf-8")
            old_time = time.time() - 10 * 86400
            os.utime(old_file, (old_time, old_time))
            summary = summarize_brain_transcripts(brain_dir=brain, days=1)
            self.assertEqual(summary["conversations"], 1)
            self.assertEqual(summary["user_messages"], 1)


class TestFormatStatsReport(unittest.TestCase):
    def test_report_with_and_without_brain(self) -> None:
        ligong = summarize_ligong_stats(
            [
                {
                    "status": "completed",
                    "model": "m",
                    "turns_completed": 1,
                    "estimated_prompt_tokens": 10,
                    "estimated_output_tokens": 5,
                }
            ]
        )
        text = format_stats_report(
            ligong,
            brain_summary={
                "conversations": 1,
                "user_messages": 2,
                "brain_turns": 3,
                "estimated_brain_input_tokens": 100,
                "estimated_brain_output_tokens": 200,
            },
        )
        self.assertIn("Token & Workload Telemetry", text)
        self.assertIn("Per-model breakdown", text)
        self.assertIn("Brain (Antigravity)", text)
        self.assertIn("estimates", text)

        text2 = format_stats_report(ligong)
        self.assertNotIn("Brain (Antigravity)", text2)

    def test_report_with_codex(self) -> None:
        ligong = summarize_ligong_stats([])
        text = format_stats_report(
            ligong,
            codex_summary={
                "sessions": 2,
                "tasks_completed": 3,
                "total_tokens": 1000,
                "input_tokens": 500,
                "cached_input_tokens": 100,
                "output_tokens": 300,
                "reasoning_output_tokens": 100,
            },
        )
        self.assertIn("Codex Brain", text)
        self.assertIn("Tasks completed", text)
        self.assertIn("Sessions", text)
        self.assertIn("1,000", text)


class TestSummarizeCodexSessions(unittest.TestCase):
    def test_missing_dir(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            s = summarize_codex_sessions(codex_dir=Path(d) / "nope")
            self.assertEqual(s["sessions"], 0)
            self.assertEqual(s["tasks_completed"], 0)
            self.assertEqual(s["total_tokens"], 0)
            self.assertEqual(s["input_tokens"], 0)
            self.assertEqual(s["output_tokens"], 0)

    def test_parse_token_count_and_task_complete(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sess = Path(d) / "sessions"
            f = sess / "rollout" / "s1.jsonl"
            f.parent.mkdir(parents=True)
            f.write_text(
                '{"type":"event_msg","payload":{"type":"task_complete"}}\n'
                '{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":'
                '{"input_tokens":100,"cached_input_tokens":20,"output_tokens":50,'
                '"reasoning_output_tokens":10,"total_tokens":180}}}}\n'
                '{"type":"event_msg","payload":{"type":"token_count","info":{"total_token_usage":'
                '{"input_tokens":200,"cached_input_tokens":30,"output_tokens":60,'
                '"reasoning_output_tokens":15,"total_tokens":305}}}}\n'
                '{"type":"other"}\n',
                encoding="utf-8",
            )
            s = summarize_codex_sessions(codex_dir=sess)
            self.assertEqual(s["sessions"], 1)
            self.assertEqual(s["tasks_completed"], 1)
            # last token_count event wins
            self.assertEqual(s["input_tokens"], 200)
            self.assertEqual(s["cached_input_tokens"], 30)
            self.assertEqual(s["output_tokens"], 60)
            self.assertEqual(s["reasoning_output_tokens"], 15)
            self.assertEqual(s["total_tokens"], 305)

    def test_days_filter(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            sess = Path(d) / "sessions"
            old = sess / "old" / "a.jsonl"
            new = sess / "new" / "b.jsonl"
            old.parent.mkdir(parents=True)
            new.parent.mkdir(parents=True)
            old.write_text(
                '{"type":"event_msg","payload":{"type":"task_complete"}}\n',
                encoding="utf-8",
            )
            new.write_text(
                '{"type":"event_msg","payload":{"type":"task_complete"}}\n',
                encoding="utf-8",
            )
            old_time = time.time() - 10 * 86400
            os.utime(old, (old_time, old_time))
            s = summarize_codex_sessions(codex_dir=sess, days=1)
            self.assertEqual(s["sessions"], 1)
            self.assertEqual(s["tasks_completed"], 1)


class TestIngestStreamLineUsage(unittest.TestCase):
    def test_usage_extraction(self) -> None:
        rec = TaskRecord(task_id="q-test", prompt="p", repo_dir="/tmp", exec_cwd="/tmp")
        _ingest_stream_line(
            rec,
            '{"type":"assistant","message":{"content":[{"type":"text","text":"hi"}]},'
            '"usage":{"context_usage_ratio":0.3}}',
        )
        self.assertEqual(rec.context_usage_ratio, 0.3)

        _ingest_stream_line(
            rec,
            '{"type":"assistant","message":{"content":[{"type":"text","text":"hi"}]},'
            '"usage":{"context_usage_ratio":0.2}}',
        )
        self.assertEqual(rec.context_usage_ratio, 0.3)

        _ingest_stream_line(
            rec,
            '{"type":"result","subtype":"success","duration_api_ms":1234,'
            '"usage":{"input_tokens":500,"output_tokens":250,"context_usage_ratio":0.9}}',
        )
        self.assertEqual(rec.duration_api_ms, 1234)
        self.assertEqual(rec.reported_input_tokens, 500)
        self.assertEqual(rec.reported_output_tokens, 250)
        self.assertEqual(rec.context_usage_ratio, 0.9)

        full = rec.to_full_dict()
        self.assertEqual(full["usage"]["reported_input_tokens"], 500)
        self.assertEqual(full["usage"]["reported_output_tokens"], 250)
        self.assertEqual(full["usage"]["context_usage_ratio"], 0.9)
        self.assertEqual(full["usage"]["duration_api_ms"], 1234)


class TestCliStatsParser(unittest.TestCase):
    def test_stats_flags(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["stats"])
        self.assertEqual(args.command, "stats")
        self.assertIsNone(args.days)
        self.assertFalse(args.json)
        self.assertFalse(args.no_brain)
        self.assertIsNone(args.stats_file)

        args2 = parser.parse_args(
            ["stats", "--days", "7", "--json", "--no-brain", "--stats-file", "/tmp/s.jsonl"]
        )
        self.assertEqual(args2.days, 7)
        self.assertTrue(args2.json)
        self.assertTrue(args2.no_brain)
        self.assertEqual(args2.stats_file, "/tmp/s.jsonl")


if __name__ == "__main__":
    unittest.main()
