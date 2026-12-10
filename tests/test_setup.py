import tempfile
import unittest
from pathlib import Path

from ligong.setup import (
    LIGONG_MCP_END,
    LIGONG_MCP_START,
    QODER_WORKER_END,
    QODER_WORKER_START,
    setup_brain,
    upsert_codex_mcp_toml,
    upsert_marked_block,
)


class TestUpsertMarkedBlock(unittest.TestCase):
    def test_insert_then_replace_preserves_other_content(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "GEMINI.md"
            p.write_text("# CodeGraph Rules\n\nKeep me.\n", encoding="utf-8")

            res = upsert_marked_block(p, "Block A")
            self.assertEqual(res["action"], "inserted")
            self.assertTrue(res["written"])

            content = p.read_text(encoding="utf-8")
            self.assertIn("# CodeGraph Rules", content)
            self.assertIn("Keep me.", content)
            self.assertIn(QODER_WORKER_START, content)
            self.assertIn("Block A", content)

            res2 = upsert_marked_block(p, "Block B")
            self.assertEqual(res2["action"], "replaced")
            content2 = p.read_text(encoding="utf-8")
            self.assertIn("# CodeGraph Rules", content2)
            self.assertIn("Keep me.", content2)
            self.assertNotIn("Block A", content2)
            self.assertIn("Block B", content2)
            self.assertEqual(content2.count(QODER_WORKER_START), 1)
            self.assertEqual(content2.count(QODER_WORKER_END), 1)

            res3 = upsert_marked_block(p, "Block B")
            self.assertEqual(res3["action"], "unchanged")
            self.assertFalse(res3["written"])

    def test_dry_run_makes_no_writes(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "AGENTS.md"
            res = upsert_marked_block(p, "Block", dry_run=True)
            self.assertEqual(res["action"], "inserted")
            self.assertFalse(res["written"])
            self.assertFalse(p.exists())


class TestUpsertCodexMcpToml(unittest.TestCase):
    def test_skip_when_already_defined_outside(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "config.toml"
            cfg.write_text(
                '[mcp_servers.ligong]\ncommand = "existing"\n', encoding="utf-8"
            )
            res = upsert_codex_mcp_toml(
                cfg, "/bin/ligong-mcp", "/bin/qodercli", "M", "high"
            )
            self.assertEqual(res["action"], "skipped")
            self.assertFalse(res["written"])
            self.assertNotIn(LIGONG_MCP_START, cfg.read_text(encoding="utf-8"))

    def test_idempotent_update(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "config.toml"
            res = upsert_codex_mcp_toml(
                cfg, "/bin/ligong-mcp", "/bin/qodercli", "M", "high"
            )
            self.assertEqual(res["action"], "inserted")
            content = cfg.read_text(encoding="utf-8")
            self.assertIn(LIGONG_MCP_START, content)
            self.assertIn("[mcp_servers.ligong]", content)
            self.assertIn("QODERCLI_BIN", content)

            res2 = upsert_codex_mcp_toml(
                cfg, "/opt/ligong-mcp", "/bin/qodercli", "M", "high"
            )
            self.assertEqual(res2["action"], "replaced")
            content2 = cfg.read_text(encoding="utf-8")
            self.assertIn("/opt/ligong-mcp", content2)
            self.assertEqual(content2.count(LIGONG_MCP_START), 1)
            self.assertEqual(content2.count(LIGONG_MCP_END), 1)


class TestSetupBrain(unittest.TestCase):
    def test_antigravity(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            res = setup_brain("antigravity", home_dir=home)
            self.assertTrue(res["ok"])
            gemini = home / ".gemini" / "GEMINI.md"
            skill = home / ".gemini" / "config" / "skills" / "qoder-worker" / "SKILL.md"
            self.assertTrue(gemini.exists())
            self.assertTrue(skill.exists())
            content = gemini.read_text(encoding="utf-8")
            self.assertIn("WaitMsBeforeAsync=500", content)
            self.assertIn("ligong run", content)
            self.assertIn("ligong batch", content)
            self.assertIn("ligong merge", content)
            self.assertIn(QODER_WORKER_START, content)
            self.assertIn("qoder-worker", skill.read_text(encoding="utf-8"))

    def test_codex_with_mcp(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            res = setup_brain("codex", with_mcp=True, home_dir=home)
            self.assertTrue(res["ok"])
            agents = home / ".codex" / "AGENTS.md"
            skill = home / ".codex" / "skills" / "qoder-worker" / "SKILL.md"
            cfg = home / ".codex" / "config.toml"
            self.assertTrue(agents.exists())
            self.assertTrue(skill.exists())
            self.assertTrue(cfg.exists())
            acontent = agents.read_text(encoding="utf-8")
            self.assertIn("ligong batch --cwd <repo> --tasks-file <file>", acontent)
            self.assertIn("run_qoder_batch", acontent)
            self.assertIn("dispatch_to_qoder", acontent)
            self.assertIn("resume_hint", acontent)
            ccontent = cfg.read_text(encoding="utf-8")
            self.assertIn("[mcp_servers.ligong]", ccontent)
            self.assertIn("QODERCLI_BIN", ccontent)
            self.assertIn(LIGONG_MCP_START, ccontent)
            self.assertIn(LIGONG_MCP_END, ccontent)

    def test_claude(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            res = setup_brain("claude", home_dir=home)
            self.assertTrue(res["ok"])
            claude = home / ".claude" / "CLAUDE.md"
            self.assertTrue(claude.exists())
            self.assertIn(
                "Ligong (Qoder Worker) Delegation", claude.read_text(encoding="utf-8")
            )

    def test_dry_run_no_writes(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            res = setup_brain("antigravity", dry_run=True, home_dir=home)
            self.assertTrue(res["ok"])
            self.assertFalse((home / ".gemini").exists())
            for f in res["files"]:
                self.assertFalse(f["written"])
                self.assertTrue(f["dry_run"])

    def test_unknown_brain_raises(self) -> None:
        with self.assertRaises(ValueError):
            setup_brain("nope")


if __name__ == "__main__":
    unittest.main()
