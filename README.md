<div align="center">

# 🧱 coolie-qoder-mcp

**Coolie（苦力）— 让顶级大模型当「大脑」，把本地 `qodercli` 驯化成极速、零轮询、可并发的「搬砖苦力」**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MCP](https://img.shields.io/badge/MCP-2.x-6B4FBB?logo=anthropic&logoColor=white)](https://modelcontextprotocol.io/)
[![uv](https://img.shields.io/badge/Package_Manager-uv-DE5FE9?logo=astral&logoColor=white)](https://docs.astral.sh/uv/)
[![Zero Polling](https://img.shields.io/badge/Orchestration-Zero_Polling-10B981)](#-为什么需要-coolie)
[![Default Model](https://img.shields.io/badge/Default-Qwen4--Max_(max)-2563EB)](#-环境变量)

[核心痛点](#-为什么需要-coolie) •
[架构流程](#-架构与工作流) •
[快速开始](#-快速开始) •
[CLI 命令](#-cli-使用指南) •
[MCP 模式](#-mcp-server-模式) •
[多大脑支持矩阵](#-多大脑支持矩阵) •
[大脑接入](#-接入-antigravity--其他大脑)

</div>

---

## 💡 为什么需要 Coolie？

当你手上有**贵但聪明的主力大脑**（如 Gemini 4 Neon / Claude / GPT），同时公司又配了**免费/高配额的 `qodercli`**，最理想的工程模式是 **Architect（大脑规划 + 审查）+ Coolie（苦力写代码 + 跑测试）**。

但直接裸用 `qodercli` 或普通 MCP 封装往往踩坑无数：

| 痛点 | 传统做法 / 裸调 MCP | 🧱 Coolie 方案 |
| :--- | :--- | :--- |
| **烧大脑额度** | 设 `schedule` 定时闹钟反复查岗，每 1~2 分钟重传全上下文空转 | **零轮询事件唤醒**：进程跑完操作系统一次性通知大脑，全程仅 1 次派活 + 1 次验收 |
| **MCP 3 分钟超时** | 同步 MCP 调用超过 180s 直接 `context deadline exceeded` | CLI 无 180s 限制；MCP 模式内置 `asyncio.shield` 防超时 + `wait_qoder_task` 无缝接力 |
| **大任务串行慢** | 20+ 文件单路啃 30 轮直接超时，且吐空白错误不知卡在哪 | **`coolie batch` 单命令多路并发**（内部 `asyncio` 并行，全部完结仅唤醒大脑 1 次） |
| **黑盒排错** | `-o json` 只有结束才刷新 stdout，超时返回一片空白 | **实时 `stream-json` 追踪**：随时掌握 `turns_completed`、`last_activity`、`session_id` 与 `resume_hint` |
| **启动卡顿** | `qodercli` 自动加载外部 Office/Context MCP 插件拖慢启动 | 默认 **`--strict-mcp-config`** 秒级冷启动，保留全部原生代码读写与终端工具 |
| **污染主工作区** | 苦力直接在当前分支乱改，难回滚 | **独立 Git Worktree 隔离** + `coolie merge` 安全合并（遇冲突自动 `git merge --abort`） |

---

## 🧭 架构与工作流

### 总体协作流程

```mermaid
flowchart LR
    U["👤 开发者提出需求"] --> B["🧠 主力大脑<br/>(Gemini / Claude / GPT)"]
    B -->|"小改动 / 问答"| B
    B -->|"拆解 Spec & 验收命令"| C{"🧱 coolie CLI"}

    C -->|"单任务 (≤6 文件)"| R["coolie run<br/>独立 Worktree"]
    C -->|"大任务 (>6 文件 / 大 PR)"| BA["coolie batch<br/>单命令并发 2~4 路"]

    R --> Q1["⚙️ qodercli (stream-json)<br/>DeepSeek-V4-Pro · high"]
    BA --> Q2["⚙️ Worker A (Worktree / 只读)"]
    BA --> Q3["⚙️ Worker B (Worktree / 只读)"]
    BA --> Q4["⚙️ Worker C (测试 / 复现)"]

    Q1 --> AGG["📦 汇总结构化 JSON<br/>result · session_id · git_diff"]
    Q2 --> AGG
    Q3 --> AGG
    Q4 --> AGG

    AGG -->|"OS 进程退出 · 仅唤醒 1 次"| REV["🔍 大脑审查 Diff 与测试结果"]
    REV -->|"✅ 验收通过"| M["🔀 coolie merge<br/>自动提交 · 合并 · 清理"]
    REV -->|"🛠️ 局部返工"| RES["🔄 coolie run -r session_id<br/>原会话续修"]
    REV -->|"🗑️ 放弃改动"| CL["🧹 coolie clean<br/>强制清理 Worktree"]
```

### 零轮询时序（省额度原理）

```mermaid
sequenceDiagram
    participant Brain as 🧠 主力大脑 (Antigravity)
    participant Coolie as 🧱 coolie batch / run
    participant Qoder as ⚙️ qodercli (DeepSeek-V4-Pro)

    Brain->>Coolie: 1. 下发任务 Spec (后台执行，立即结束本轮)
    Note over Brain: 💤 大脑休眠：0 轮询 / 0 定时闹钟 / 0 额度消耗
    par 内部并发执行
        Coolie->>Qoder: 启动 Worker 1 (stream-json + --strict-mcp-config)
        Coolie->>Qoder: 启动 Worker 2 (stream-json + --strict-mcp-config)
    end
    Qoder-->>Coolie: 实时流式事件 (session_id / turns / tool_use / result)
    Coolie->>Coolie: 采集 git status + git diff + 未跟踪文本文件预览
    Coolie-->>Brain: 2. 进程退出，一次性返回聚合 JSON
    Brain->>Coolie: 3. 审查通过 → coolie merge 一键合并清理
```

---

## ✨ 核心特性

- ⚡ **极速冷启动**：默认 `--strict-mcp-config`，自动屏蔽 Qoder 外部 Office/插件 MCP，启动零阻塞，完整保留 `Read`/`Edit`/`Write`/`Bash`/`Grep`/`Glob` 等原生工具。
- 📡 **实时 `stream-json` 追踪 + 超时保现场**：实时提取 `session_id`、`turns_completed`、`last_activity`；即使撞到超时也会保留已跑轮次、`partial_text`、`git_diff` 与一键续跑命令 `resume_hint`。
- 🔀 **单命令多路并发 (`coolie batch`)**：一个 JSON 清单即可同时跑多个隔离 Qoder 子进程，全部结束后只唤醒大脑一次。
- 🌿 **Git Worktree 安全隔离**：所有 worktree 统一托管在 `~/.cache/qoder-mcp/worktrees/`，绝不污染主仓库 `git status`；内置未跟踪文本文件 diff 预览（自动跳过二进制文件）。
- 🛡️ **原子合并 & 冲突回滚 (`coolie merge`)**：合并前校验主仓库干净、自动提交 worktree 改动、`--no-ff` 合并；一旦冲突立刻 `git merge --abort`，保证主仓库毫发无损。
- 🔌 **双模运行**：同时提供零轮询 **`coolie` CLI** 与标准 **`coolie-mcp` Server**（基于官方 `mcp 2.x`）。

---

## 🚀 快速开始

### 前置条件

- Python `>= 3.10` & [`uv`](https://docs.astral.sh/uv/)
- 本地已安装并登录 [`qodercli`](https://qoder.com/)（建议 `>= 1.0.47`）

### 安装与配置全局命令

```bash
git clone git@github.com:qianxunslimg/coolie-qoder-mcp.git
cd coolie-qoder-mcp
uv sync

# 软链到 PATH，任意目录直接敲 coolie
ln -sf "$PWD/.venv/bin/coolie" ~/.local/bin/coolie
```

### 一键自检

```bash
coolie doctor
```

正常输出示例：

```json
{
  "ok": true,
  "qodercli_bin": "/home/user/.local/bin/qodercli",
  "qodercli_version": "1.0.47",
  "default_model": "DeepSeek-V4-Pro",
  "default_reasoning_effort": "high",
  "error": null
}
```

---

## 🛠️ CLI 使用指南

### 1. 查看账号可用模型

```bash
coolie models
```

### 2. 单任务派发 (`coolie run`)

```bash
# ✍️ 写代码模式：默认自动建隔离 worktree + DeepSeek-V4-Pro + high 推理
coolie run --cwd /path/to/repo --worktree-name feat-auth \
  "在 src/auth.py 实现 JWT 校验并补全单测，完成后运行 pytest 验证"

# 📖 只读审查模式：不建 worktree
coolie run --cwd /path/to/repo --no-worktree \
  "基于 git diff main..HEAD 做代码审查并输出分级问题清单"

# 📄 长 Spec 文件输入
coolie run --cwd /path/to/repo --worktree-name refactor-db -f /tmp/spec.md

# 🔄 原会话续修（保留上一轮上下文）
coolie run --cwd <worktree_path> --no-worktree -r <session_id> \
  "修复 Review 中指出的边界条件并重跑单测"
```

### 3. 多路并行批处理 (`coolie batch`)

准备任务清单 `/tmp/tasks.json`：

```json
[
  {
    "name": "part-core",
    "use_worktree": false,
    "prompt": "审查 core 模块 5 个核心文件并给出边界分析..."
  },
  {
    "name": "part-cli",
    "use_worktree": false,
    "prompt": "审查 cli 与 backend 集成逻辑及文档一致性..."
  },
  {
    "name": "tests",
    "use_worktree": false,
    "prompt": "运行全量 pytest 并汇报失败用例与耗时..."
  }
]
```

一条命令并发执行：

```bash
coolie batch --cwd /path/to/repo --tasks-file /tmp/tasks.json --concurrency 4
```

### 4. 验收合并与清理 (`coolie merge` / `coolie clean`)

```bash
# ✅ 验收通过：自动提交 worktree → 合并回主分支 → 清理 worktree 与临时分支
coolie merge --repo /path/to/repo \
  --worktree ~/.cache/qoder-mcp/worktrees/my-repo/feat-auth \
  --branch qoder/feat-auth

# 🗑️ 放弃改动：强制移除 worktree 并删掉临时分支
coolie clean --repo /path/to/repo \
  --worktree ~/.cache/qoder-mcp/worktrees/my-repo/feat-auth \
  --branch qoder/feat-auth --force
```

### 5. 令牌与工作量遥测 (`coolie stats`)

Coolie 会把每次任务的令牌估算与工作量指标追加写入本地账本 `~/.cache/coolie/stats.jsonl`（可用 `COOLIE_STATS_FILE` 覆盖），并可与 Antigravity 大脑转录对比：

```bash
# 查看 Coolie 任务与大脑转录的令牌/工作量估算仪表盘
coolie stats

# 只看最近 7 天
coolie stats --days 7

# 输出 JSON（方便脚本消费）
coolie stats --json

# 只看某个大脑
coolie stats --brain codex
coolie stats --brain antigravity
coolie stats --brain all

# 跳过大脑转录对比（等价于 --brain none）
coolie stats --no-brain

# 指定统计账本文件
coolie stats --stats-file /path/to/stats.jsonl
```

> [!NOTE]
> 企业版 `qodercli` 会将精确计费令牌归零，因此报告中的令牌数字均为估算值。

---

## 🔌 MCP Server 模式

如果你希望在 **Claude Desktop / Cursor / Zed** 等仅支持 MCP 的客户端里使用，仓库内置完整的 `coolie-mcp` 标准 stdio 服务：

```json
{
  "mcpServers": {
    "coolie": {
      "command": "/abs/path/to/coolie-qoder-mcp/.venv/bin/coolie-mcp",
      "env": {
        "QODERCLI_BIN": "/home/user/.local/bin/qodercli",
        "QODER_DEFAULT_MODEL": "DeepSeek-V4-Pro",
        "QODER_DEFAULT_REASONING_EFFORT": "high"
      }
    }
  }
}
```

<details>
<summary>📋 查看 MCP 模式暴露的全部 10 个工具</summary>

| 工具名 | 用途 |
| :--- | :--- |
| `list_qoder_models` | 列出当前 `qodercli` 账号可用模型与默认配置 |
| `dispatch_to_qoder` | 派发任务（内置 120s 安全等待，防 180s MCP 超时，超时自动转后台不杀进程） |
| `run_qoder_batch` | 单命令并行派发多个任务（内置并发信号量与安全等待，未完成返回 `status='running'` + `next_action`） |
| `wait_qoder_task` | 继续阻塞等待后台任务完成并返回完整结果与 `git_diff` |
| `start_qoder_task` | 立即后台起跑任务（便于并行多开） |
| `get_qoder_task` | 查询任务实时进度（`turns_completed`、`last_activity`）或最终结果 |
| `list_qoder_tasks` | 查看当前 MCP 会话内的全部任务 |
| `cancel_qoder_task` | 终止运行中的后台任务 |
| `merge_qoder_worktree` | 自动提交、合并回主分支并清理 worktree（冲突自动回滚） |
| `cleanup_qoder_worktree` | 移除 worktree（可选删除临时分支） |

</details>

---

## 🧠 多大脑支持矩阵

`coolie setup <brain>` 一条命令即可把 Coolie 工作流接入不同大脑；重复执行只会覆盖 `<!-- QODER_WORKER_START/END -->` 标记块内的规则，绝不改动其它内容（如 CodeGraph 规则）。

| 大脑 | 安装命令 | 写入内容 | 统计 |
| :--- | :--- | :--- | :--- |
| **Antigravity** | `coolie setup antigravity` | `~/.gemini/GEMINI.md`（零轮询规则）+ `~/.gemini/config/skills/qoder-worker/SKILL.md` | `coolie stats --brain antigravity` |
| **VS Code Codex / Codex CLI** | `coolie setup codex`<br/>`coolie setup codex --with-mcp` | `~/.codex/AGENTS.md`（自动分流规则）+ `~/.codex/skills/qoder-worker/SKILL.md`（`--with-mcp` 额外把 `[mcp_servers.coolie]` 写入 `~/.codex/config.toml`） | `coolie stats --brain codex` |
| **Claude Code** | `coolie setup claude` | `~/.claude/CLAUDE.md`（委派规则） | — |

预览改动（不写盘）：`coolie setup codex --with-mcp --dry-run`

查看所有大脑：`coolie stats --brain all`（默认）

---

## 🤖 接入 Antigravity / 其他大脑

> [!TIP]
> 在 **Antigravity** 中，推荐直接在全局规则 `~/.gemini/GEMINI.md` 中配置 **CLI 零轮询模式**（无需在 `mcp_config.json` 中重复挂载），避免 MCP 180s 超时与双路径干扰。

<details>
<summary>📝 推荐写入 <code>~/.gemini/GEMINI.md</code> 的自动分流规则</summary>

```markdown
## Coolie (Qoder Worker) Auto-Delegation

- **Handle directly**: pure Q&A, quick lookups, architecture planning, root-cause debugging, and small edits (1–2 files or ≤30 lines).
- **Auto-delegate via `coolie` CLI (`DeepSeek-V4-Pro` + `high`)**: new features, multi-file refactoring, tests, batch edits, and PR reviews.
- **Rules**:
  1. Split >6 files or large PR reviews upfront into 2–4 subtasks via ONE `coolie batch --cwd <repo> --tasks-file <file>`.
  2. For a single focused task, run `coolie run --cwd <repo> --worktree-name <slug> "<spec>"` in background (`WaitMsBeforeAsync=500`).
  3. NEVER use `schedule` timers or polling loops — let OS background-task completion wake you ONCE.
  4. Review returned `git_diff`, then run `coolie merge` (or `coolie clean --force`).
```

</details>

---

## ⚙️ 环境变量

| 变量名 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `QODER_DEFAULT_MODEL` | `Qwen4-Max` | 默认调用的 Qoder 模型（显式传 `-m` 可覆盖） |
| `QODER_DEFAULT_REASONING_EFFORT` | `max` | 默认思考深度（如 `low` / `medium` / `high` / `xhigh` / `max`，置空则不传） |
| `QODERCLI_BIN` | 自动探测 `PATH` / `~/.local/bin/qodercli` | 自定义 `qodercli` 可执行文件路径 |
| `QODER_MCP_WORKTREE_ROOT` | `~/.cache/qoder-mcp/worktrees` | 隔离 worktree 的统一存放根目录 |

---

## 📂 项目结构

```text
coolie-qoder-mcp/
├── pyproject.toml           # 项目元数据与 coolie / coolie-mcp 入口
├── README.md                # 项目文档
├── src/coolie/
│   ├── __init__.py
│   ├── cli.py               # 零轮询 CLI (run / batch / merge / clean / models / doctor / stats / setup)
│   ├── server.py            # stream-json 执行引擎 & MCP 2.x Server
│   ├── setup.py             # 幂等多大脑安装器 (antigravity / codex / claude)
│   ├── stats.py             # 令牌估算、账本持久化、工作量汇总与仪表盘
│   └── git_ops.py           # Worktree 隔离、未跟踪文件 diff 预览、安全合并回滚
└── tests/
    ├── test_server.py       # CLI 参数、stream-json 解析与超时字段单测
    ├── test_setup.py        # 多大脑安装器幂等性与 dry-run 单测
    ├── test_stats.py        # 令牌估算、账本读写、汇总与大脑转录解析单测
    └── test_git_ops.py      # 真实临时 Git 仓库异步集成测试（含冲突回滚）
```

---

## 🧪 本地测试

```bash
uv run python -m unittest discover -s tests -v
```

> [!NOTE]
> 集成测试使用 `tempfile.TemporaryDirectory` 在临时目录创建真实 Git 仓库验证 worktree、未跟踪文件 diff 预览、自动合并与冲突 `git merge --abort`，不会改动你的任何真实仓库。
