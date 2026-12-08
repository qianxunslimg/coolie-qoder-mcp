from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path

from qoder_mcp import git_ops
from qoder_mcp.git_ops import (
    collect_git_changes,
    create_worktree,
    merge_worktree_branch,
    remove_worktree,
)


class GitOpsIntegrationTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.repo = self.root / "repo"
        self.repo.mkdir()

        self._prev_worktree_root = git_ops.DEFAULT_WORKTREE_ROOT
        git_ops.DEFAULT_WORKTREE_ROOT = self.root / "_worktrees"

        self._git("init")
        self._git("config", "user.email", "test@example.com")
        self._git("config", "user.name", "Test User")

    def tearDown(self) -> None:
        git_ops.DEFAULT_WORKTREE_ROOT = self._prev_worktree_root
        self._tmp.cleanup()

    def _git(self, *args: str) -> str:
        proc = subprocess.run(
            ["git", "-C", str(self.repo), *args],
            check=True,
            capture_output=True,
            text=True,
        )
        return proc.stdout

    def _commit(self, message: str) -> None:
        self._git("add", "-A")
        self._git("commit", "-m", message)

    async def test_collect_git_changes_includes_tracked_and_untracked(self) -> None:
        (self.repo / "tracked.txt").write_text("original\n", encoding="utf-8")
        self._commit("initial")

        worktree_path, branch = await create_worktree(
            str(self.repo), "task-a", worktree_name="changes"
        )
        wt = Path(worktree_path)
        (wt / "tracked.txt").write_text("modified in worktree\n", encoding="utf-8")
        (wt / "new_file.txt").write_text("fresh untracked content\n", encoding="utf-8")

        status, _stat, diff = await collect_git_changes(str(wt))

        self.assertIn("modified in worktree", diff)
        self.assertIn("=== New Untracked File: new_file.txt ===", diff)
        self.assertIn("fresh untracked content", diff)
        self.assertIn("new_file.txt", status)

        await remove_worktree(
            str(self.repo), worktree_path, branch=branch, delete_branch=True, force=True
        )

    async def test_merge_worktree_branch_merges_and_cleans_up(self) -> None:
        (self.repo / "app.txt").write_text("base\n", encoding="utf-8")
        self._commit("base")

        worktree_path, branch = await create_worktree(
            str(self.repo), "task-b", worktree_name="feature"
        )
        wt = Path(worktree_path)
        (wt / "app.txt").write_text("feature change\n", encoding="utf-8")
        (wt / "extra.txt").write_text("extra content\n", encoding="utf-8")

        result = await merge_worktree_branch(
            str(self.repo),
            worktree_path,
            branch,
            commit_message="apply feature",
            cleanup=True,
        )

        self.assertTrue(result["ok"], result)
        self.assertFalse(result["conflict"])
        self.assertEqual((self.repo / "app.txt").read_text(encoding="utf-8"), "feature change\n")
        self.assertTrue((self.repo / "extra.txt").exists())
        self.assertFalse(wt.exists())
        self.assertEqual(self._git("branch", "--list", branch).strip(), "")
        self.assertEqual(self._git("status", "--short").strip(), "")

    async def test_merge_worktree_branch_conflict_aborts_cleanly(self) -> None:
        (self.repo / "app.txt").write_text("base\n", encoding="utf-8")
        self._commit("base")

        worktree_path, branch = await create_worktree(
            str(self.repo), "task-c", worktree_name="conflict"
        )
        wt = Path(worktree_path)
        (wt / "app.txt").write_text("worktree version\n", encoding="utf-8")

        (self.repo / "app.txt").write_text("main version\n", encoding="utf-8")
        self._commit("main change")

        result = await merge_worktree_branch(str(self.repo), worktree_path, branch)

        self.assertFalse(result["ok"], result)
        self.assertTrue(result["conflict"])
        self.assertEqual(self._git("status", "--short").strip(), "")
        self.assertEqual((self.repo / "app.txt").read_text(encoding="utf-8"), "main version\n")


if __name__ == "__main__":
    unittest.main()
