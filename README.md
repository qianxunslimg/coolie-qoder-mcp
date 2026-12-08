# coolie-qoder-mcp

**Coolie（苦力）** — 把本地 `qodercli` 封装成**零轮询、流式追踪、支持单命令多路并发的 CLI + 标准 MCP 服务**，专为「顶级大脑（Gemini 4 Neon 等）+ 本地 Qoder 苦力（默认 `DeepSeek-V4-Pro` + `high` 推理档位）」打造，最大化速度与稳定性，最小化大脑额度消耗。

## 核心特性

- **极速启动 & 防外部插件卡死**：默认传入 `--strict-mcp-config`，屏蔽 Office/外部 MCP 插件启动阻塞，保留全部原生代码工具（`Read`/`Edit`/`Write`/`Bash`/`Grep`/`Glob` 等）。
- **实时 `stream-json` 进度追踪 + 超时保现场**：实时记录 `session_id`、`turns_completed`、`last_activity` 与最新输出；即使超时也会返回已跑轮次、部分输出、`git_diff` 以及一键续跑命令 `resume_hint`，绝不返回黑盒空白报错。
- **单命令多路并行（`coolie batch`）**：大任务（>6 个文件或大型 PR 审查）一次命令内部并行跑 2~4 个 `qodercli` 子进程，全部结束后只唤醒大脑 **1 次**（0 轮询、0 闹钟、极省额度）。
- **Git Worktree 隔离 + 一键合并回滚**：写代码默认自动建 worktree，验收后 `coolie merge` 一键提交、合并并清理，遇冲突自动 `git merge --abort`。
- **双模兼容**：Antigravity 下直接用 `coolie` CLI 最省额度；同时也完整提供 `coolie-mcp` 标准 MCP Server 给其他 MCP 客户端使用。

## 安装与全局命令

```bash
cd /home/plusai/maysafe/maysafe/learnspace/coolie-qoder-mcp
uv sync
ln -sf /home/plusai/maysafe/maysafe/learnspace/coolie-qoder-mcp/.venv/bin/coolie ~/.local/bin/coolie
```

## 常用命令

```bash
# 自检（检查 qodercli、默认模型与推理档位）
coolie doctor

# 列出可用模型
coolie models

# 单任务（默认 DeepSeek-V4-Pro + high + 独立 worktree）
coolie run --cwd /path/to/repo --worktree-name feat-x "实现 xxx 并跑通测试"

# 只读审查（不建 worktree）
coolie run --cwd /path/to/repo --no-worktree "审查 PR 变更..."

# 多路并行批处理（全部跑完只唤醒 1 次）
coolie batch --cwd /path/to/repo --tasks-file /tmp/tasks.json --concurrency 4

# 验收合并 + 自动清理
coolie merge --repo /path/to/repo --worktree <worktree_path> --branch <branch>

# 丢弃并清理
coolie clean --repo /path/to/repo --worktree <worktree_path> --branch <branch> --force
```

## 环境变量

- `QODER_DEFAULT_MODEL`：默认模型（默认 `DeepSeek-V4-Pro`）。
- `QODER_DEFAULT_REASONING_EFFORT`：默认推理档位（默认 `high`）。
- `QODERCLI_BIN`：自定义 `qodercli` 路径。
- `QODER_MCP_WORKTREE_ROOT`：自定义 worktree 存放目录（默认 `~/.cache/qoder-mcp/worktrees`）。
