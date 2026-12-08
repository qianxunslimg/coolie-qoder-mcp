from __future__ import annotations

import asyncio
import os
import re
import uuid
from pathlib import Path
from typing import Any

DEFAULT_WORKTREE_ROOT = Path(
    os.environ.get(
        "QODER_MCP_WORKTREE_ROOT",
        str(Path.home() / ".cache" / "qoder-mcp" / "worktrees"),
    )
)

async def run_simple_cmd(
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


async def get_git_toplevel(path: str) -> str | None:
    rc, out, _ = await run_simple_cmd(
        ["git", "rev-parse", "--show-toplevel"], cwd=path, timeout=10.0
    )
    if rc == 0 and out.strip():
        return out.strip()
    return None


def sanitize_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", name.strip()).strip("-.")
    return slug[:48] or uuid.uuid4().hex[:8]


async def create_worktree(
    repo_root: str, task_id: str, worktree_name: str | None = None
) -> tuple[str, str]:
    slug = sanitize_slug(worktree_name or task_id)
    repo_name = sanitize_slug(Path(repo_root).name)
    worktree_dir = DEFAULT_WORKTREE_ROOT / repo_name / slug
    worktree_dir.parent.mkdir(parents=True, exist_ok=True)
    branch = f"qoder/{slug}"

    rc, _, err = await run_simple_cmd(
        ["git", "worktree", "add", "-b", branch, str(worktree_dir), "HEAD"],
        cwd=repo_root,
        timeout=30.0,
    )
    if rc != 0:
        raise RuntimeError(f"Failed to create git worktree at {worktree_dir}: {err.strip()}")
    return str(worktree_dir), branch


def _is_binary(data: bytes) -> bool:
    return b"\x00" in data[:8192]


def _format_untracked_previews(
    git_root: str, untracked_paths: list[str], budget: int
) -> list[str]:
    sections: list[str] = []
    for rel_path in untracked_paths:
        if budget <= 0:
            break
        path = Path(git_root) / rel_path
        try:
            if not path.is_file():
                continue
            with path.open("rb") as fh:
                data = fh.read(max(budget + 8192, 8192))
        except OSError:
            continue
        if _is_binary(data):
            continue

        text = data.decode("utf-8", errors="replace")
        block = f"=== New Untracked File: {rel_path} ===\n{text}"
        if len(block) > budget:
            block = block[:budget] + "\n... [truncated] ..."
        sections.append(block)
        budget -= len(block)
    return sections


async def collect_git_changes(
    exec_cwd: str, max_diff_chars: int = 20000
) -> tuple[str, str, str]:
    git_root = await get_git_toplevel(exec_cwd)
    if not git_root:
        return "", "", ""

    _, status_out, _ = await run_simple_cmd(
        ["git", "status", "--short"], cwd=exec_cwd, timeout=15.0
    )
    _, stat_out, _ = await run_simple_cmd(
        ["git", "diff", "--stat", "HEAD"], cwd=exec_cwd, timeout=15.0
    )
    _, diff_out, _ = await run_simple_cmd(
        ["git", "diff", "HEAD"], cwd=exec_cwd, timeout=20.0
    )

    _, untracked_out, _ = await run_simple_cmd(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=git_root,
        timeout=15.0,
    )
    untracked_paths = [line.strip() for line in untracked_out.splitlines() if line.strip()]

    sections: list[str] = [diff_out] if diff_out else []
    remaining = max_diff_chars - len(diff_out)
    sections.extend(_format_untracked_previews(git_root, untracked_paths, remaining))
    combined = "\n\n".join(s for s in sections if s)

    if len(combined) > max_diff_chars:
        combined = (
            combined[:max_diff_chars]
            + f"\n\n... [truncated: total {len(combined)} chars, limit {max_diff_chars}] ..."
        )

    return status_out.strip(), stat_out.strip(), combined


async def remove_worktree(
    repo_dir: str,
    worktree_path: str,
    branch: str | None = None,
    delete_branch: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    repo_root = await get_git_toplevel(str(Path(repo_dir).expanduser().resolve()))
    if not repo_root:
        return {"ok": False, "error": f"Not a git repository: {repo_dir}"}

    rm_cmd = ["git", "worktree", "remove"]
    if force:
        rm_cmd.append("--force")
    rm_cmd.append(worktree_path)

    rc, out, err = await run_simple_cmd(rm_cmd, cwd=repo_root, timeout=30.0)
    if rc != 0:
        return {
            "ok": False,
            "worktree_path": worktree_path,
            "error": err.strip() or out.strip(),
        }

    branch_deleted = False
    branch_error: str | None = None
    if delete_branch and branch:
        flag = "-D" if force else "-d"
        b_rc, _, b_err = await run_simple_cmd(
            ["git", "branch", flag, branch], cwd=repo_root, timeout=15.0
        )
        branch_deleted = b_rc == 0
        if not branch_deleted:
            branch_error = b_err.strip()

    return {
        "ok": True,
        "worktree_path": worktree_path,
        "branch": branch,
        "branch_deleted": branch_deleted,
        "branch_error": branch_error,
    }


async def merge_worktree_branch(
    repo_dir: str,
    worktree_path: str,
    branch: str,
    commit_message: str | None = None,
    cleanup: bool = True,
) -> dict[str, Any]:
    repo_root = await get_git_toplevel(str(Path(repo_dir).expanduser().resolve()))
    if not repo_root:
        return {"ok": False, "conflict": False, "error": f"Not a git repository: {repo_dir}"}

    _, main_status, _ = await run_simple_cmd(
        ["git", "status", "--porcelain"], cwd=repo_root, timeout=15.0
    )
    if main_status.strip():
        return {
            "ok": False,
            "conflict": False,
            "branch": branch,
            "error": (
                "Main repository has uncommitted changes; commit or stash them "
                f"before merging {branch}."
            ),
        }

    _, wt_status, _ = await run_simple_cmd(
        ["git", "status", "--porcelain"], cwd=worktree_path, timeout=15.0
    )
    worktree_committed = False
    if wt_status.strip():
        add_rc, _, add_err = await run_simple_cmd(
            ["git", "add", "-A"], cwd=worktree_path, timeout=30.0
        )
        if add_rc != 0:
            return {
                "ok": False,
                "conflict": False,
                "branch": branch,
                "error": f"Failed to stage worktree changes: {add_err.strip()}",
            }
        message = commit_message or f"feat(qoder): apply {branch}"
        commit_rc, _, commit_err = await run_simple_cmd(
            ["git", "commit", "-m", message], cwd=worktree_path, timeout=30.0
        )
        if commit_rc != 0:
            return {
                "ok": False,
                "conflict": False,
                "branch": branch,
                "error": f"Failed to commit worktree changes: {commit_err.strip()}",
            }
        worktree_committed = True

    merge_msg = commit_message or f"feat(qoder): merge {branch}"
    merge_rc, merge_out, merge_err = await run_simple_cmd(
        ["git", "merge", "--no-ff", branch, "-m", merge_msg],
        cwd=repo_root,
        timeout=60.0,
    )
    if merge_rc != 0:
        rev_rc, _, _ = await run_simple_cmd(
            ["git", "rev-parse", "-q", "--verify", "MERGE_HEAD"],
            cwd=repo_root,
            timeout=10.0,
        )
        in_merge = rev_rc == 0
        if in_merge:
            await run_simple_cmd(
                ["git", "merge", "--abort"], cwd=repo_root, timeout=30.0
            )
        return {
            "ok": False,
            "conflict": in_merge,
            "branch": branch,
            "error": merge_err.strip() or merge_out.strip() or "git merge failed",
        }

    result: dict[str, Any] = {
        "ok": True,
        "conflict": False,
        "branch": branch,
        "worktree_committed": worktree_committed,
        "merge_output": merge_out.strip(),
    }

    if cleanup:
        cleanup_result = await remove_worktree(
            repo_root, worktree_path, branch=branch, delete_branch=True
        )
        result["worktree_removed"] = cleanup_result.get("ok", False)
        result["branch_deleted"] = cleanup_result.get("branch_deleted", False)
        if not cleanup_result.get("ok", False):
            result["cleanup_error"] = cleanup_result.get("error")
        elif cleanup_result.get("branch_error"):
            result["branch_error"] = cleanup_result.get("branch_error")

    return result
