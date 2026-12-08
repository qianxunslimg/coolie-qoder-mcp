# coolie-qoder-mcp

**Coolie（苦力）** — 把本地 `qodercli` 封装成**零轮询 CLI + 标准 MCP 服务**的轻量工具，专为「顶级大脑（Gemini 4 Neon 等）+ 本地 Qoder 苦力（默认 `DeepSeek-V4-Pro`）」打造，最大程度节省大脑额度。

## 为什么提供 `coolie` CLI + `coolie-mcp` 双模式？

- **主力推荐 `coolie` CLI（零轮询、最省额度）**：
  - Antigravity 用 `run_command` 在后台拉起 `coolie run`，系统级事件唤醒——不管 Qoder 跑 30 秒还是 15 分钟，**中间 0 轮询、0 定时闹钟、0 超时**，全程只花 **1 次派活 + 1 次验收**。
- **兼容模式 `coolie-mcp`（标准 MCP Server）**：
  - 兼容任何 MCP 客户端，内置 `dispatch_to_qoder`、`wait_qoder_task`（自动防 3 分钟超时）、`merge_qoder_worktree` 等全部工具。

## 安装与全局命令

```bash
cd /home/plusai/maysafe/maysafe/learnspace/coolie-qoder-mcp
uv sync
ln -sf /home/plusai/maysafe/maysafe/learnspace/coolie-qoder-mcp/.venv/bin/coolie ~/.local/bin/coolie
```

## 常用命令

```bash
# 1. 列出可用模型
coolie models

# 2. 在独立 git worktree 派活（默认 DeepSeek-V4-Pro，输出结构化 JSON + git diff）
coolie run --cwd /path/to/repo --worktree-name feat-x "实现 xxx 并跑通测试"

# 3. 验收通过，一键提交 + 合并回主分支 + 清理 worktree 和临时分支
coolie merge --repo /path/to/repo --worktree <worktree_path> --branch <branch>

# 4. 丢弃改动并清理
coolie clean --repo /path/to/repo --worktree <worktree_path> --branch <branch> --force
```

## 环境变量

- `QODER_DEFAULT_MODEL`：默认模型（未设置时默认 `DeepSeek-V4-Pro`）。
- `QODER_DEFAULT_REASONING_EFFORT`：默认推理档位（未设置时默认 `high`；可按需改为 `low`/`medium`/`high` 或置空关闭）。
- `QODERCLI_BIN`：自定义 `qodercli` 路径。
- `QODER_MCP_WORKTREE_ROOT`：自定义 worktree 存放目录（默认 `~/.cache/qoder-mcp/worktrees`）。
