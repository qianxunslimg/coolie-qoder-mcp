import os
import unittest
from unittest import mock

from coolie.cli import build_parser
from coolie.server import (
    DEFAULT_MODEL_FALLBACK,
    DEFAULT_REASONING_EFFORT_FALLBACK,
    _build_qoder_command,
    _parse_qoder_output,
    _resolve_model,
    _resolve_reasoning_effort,
    _sanitize_slug,
    mcp,
)


class TestQoderMcpServer(unittest.TestCase):
    def test_sanitize_slug(self) -> None:
        self.assertEqual(_sanitize_slug("feat/login page!"), "feat-login-page")
        self.assertTrue(len(_sanitize_slug("   ")) > 0)

    def test_resolve_model(self) -> None:
        with mock.patch.dict(os.environ, {"QODER_DEFAULT_MODEL": "Qwen4-Max"}):
            self.assertEqual(_resolve_model(None), "Qwen4-Max")
            self.assertEqual(_resolve_model(""), "Qwen4-Max")
            self.assertEqual(_resolve_model("MiniMax-M4"), "MiniMax-M4")
        with mock.patch.dict(os.environ, {"QODER_DEFAULT_MODEL": ""}):
            self.assertIsNone(_resolve_model(None))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QODER_DEFAULT_MODEL", None)
            self.assertEqual(_resolve_model(None), DEFAULT_MODEL_FALLBACK)

    def test_resolve_reasoning_effort(self) -> None:
        with mock.patch.dict(os.environ, {"QODER_DEFAULT_REASONING_EFFORT": "medium"}):
            self.assertEqual(_resolve_reasoning_effort(None), "medium")
            self.assertEqual(_resolve_reasoning_effort("low"), "low")
        with mock.patch.dict(os.environ, {"QODER_DEFAULT_REASONING_EFFORT": ""}):
            self.assertIsNone(_resolve_reasoning_effort(None))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("QODER_DEFAULT_REASONING_EFFORT", None)
            self.assertEqual(_resolve_reasoning_effort(None), DEFAULT_REASONING_EFFORT_FALLBACK)

    def test_cli_parser(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["run", "--cwd", "/tmp/repo", "fix bug"])
        self.assertEqual(args.command, "run")
        self.assertEqual(args.cwd, "/tmp/repo")
        self.assertEqual(args.prompt, ["fix bug"])
        self.assertFalse(args.no_worktree)

    def test_build_qoder_command_basic(self) -> None:
        cmd = _build_qoder_command(
            "Add unit tests",
            "/tmp/repo",
            model="Qwen4-Max",
            permission_mode="bypass_permissions",
            resume_session_id="sess-123",
        )
        self.assertIn("-p", cmd)
        self.assertIn("-o", cmd)
        self.assertIn("json", cmd)
        self.assertIn("-m", cmd)
        self.assertIn("Qwen4-Max", cmd)
        self.assertIn("-r", cmd)
        self.assertIn("sess-123", cmd)
        self.assertEqual(cmd[-2:], ["--", "Add unit tests"])

    def test_build_qoder_command_invalid_permission_mode(self) -> None:
        with self.assertRaises(ValueError):
            _build_qoder_command("hi", "/tmp/repo", permission_mode="invalid")

    def test_parse_qoder_output_json_and_ndjson(self) -> None:
        parsed, sid = _parse_qoder_output('{"session_id": "s1", "result": "ok"}')
        self.assertEqual(sid, "s1")
        self.assertEqual(parsed["result"], "ok")

        ndjson = '{"type":"start","session_id":"s2"}\n{"type":"done","result":"finished"}\n'
        parsed2, sid2 = _parse_qoder_output(ndjson)
        self.assertEqual(sid2, "s2")
        self.assertEqual(parsed2["result"], "finished")

        raw, sid3 = _parse_qoder_output("plain text output")
        self.assertEqual(raw, "plain text output")
        self.assertIsNone(sid3)

    def test_mcp_tools_registered(self) -> None:
        tool_names = {t.name for t in mcp._tool_manager.list_tools()}
        expected = {
            "list_qoder_models",
            "dispatch_to_qoder",
            "wait_qoder_task",
            "start_qoder_task",
            "get_qoder_task",
            "list_qoder_tasks",
            "cancel_qoder_task",
            "cleanup_qoder_worktree",
            "merge_qoder_worktree",
        }
        self.assertTrue(expected.issubset(tool_names))


if __name__ == "__main__":
    unittest.main()
