# qoder-mcp

将本地 `qodercli` 封装为标准 **FastMCP** 服务的轻量仓库，适合用 **Gemini 4 Neon（大脑）** 调度 **Qoder（执行者）** 进行编码、并行多任务与隔离验收。

## 核心能力

- **Git Worktree 隔离**：默认在 `~/.cache/qoder-mcp/worktrees/<repo>/<task>` 创建独立 worktree 和 `qoder/<task>` 分支，不污染主工作区。
- **结构化回传**：自动解析 `qodercli -p -o json` 输出、提取 `session_id`（支持后续 `-r` 续聊返工），并附带 `git status`、`git diff --stat` 和截断保护后的 `git diff`。
- **同步 & 并行后台模式**：既支持单任务同步等待（`dispatch_to_qoder`），也支持同时拉起多个 Qoder 后台并行干活（`start_qoder_task` / `get_qoder_task` / `cancel_qoder_task`）。
- **一键清理**：验收合并后可通过 `cleanup_qoder_worktree` 清理 worktree 及临时分支。

## 提供的 MCP 工具

| 工具名 | 说明 |
| :--- | :--- |
| `list_qoder_models` | 列出当前 `qodercli` 账号可用的模型（如 `Qwen4-Max`、`DeepSeek-V4-Pro`、`Efficient` 等） |
| `dispatch_to_qoder` | 同步派发任务给 Qoder，返回结果、session_id 与完整 git diff |
| `start_qoder_task` | 后台异步派发任务，便于并行同时跑多个子模块 |
| `get_qoder_task` | 查询后台任务状态与最终 diff |
| `list_qoder_tasks` | 查看当前会话所有 Qoder 任务 |
| `cancel_qoder_task` | 终止卡死或不再需要的后台任务 |
| `cleanup_qoder_worktree` | 删除任务 worktree（可选顺带删除临时分支） |

## 安装依赖

```bash
cd /home/plusai/maysafe/maysafe/learnspace/qoder-mcp
uv sync
```

## 接入 Antigravity（MCP 配置）

在 Antigravity 的全局 MCP 配置文件 `~/.gemini/config/mcp_config.json`（或在 UI 的 `... > MCP Servers` 设置里）加入：

```json
{
  "mcpServers": {
    "qoder": {
      "command": "/home/plusai/maysafe/maysafe/learnspace/qoder-mcp/.venv/bin/qoder-mcp",
      "env": {
        "QODERCLI_BIN": "/home/plusai/.local/bin/qodercli"
      }
    }
  }
}
```

可选环境变量：
- `QODERCLI_BIN`：自定义 `qodercli` 可执行文件路径（默认自动查找 PATH 与 `~/.local/bin/qodercli`）。
- `QODER_DEFAULT_MODEL`：默认使用的 Qoder 模型（例如 `DeepSeek-V4-Pro`、`MiniMax-M4`、`Qwen4-Max`；调用时若显式传入 `model` 参数则会覆盖此默认值）。
- `QODER_MCP_WORKTREE_ROOT`：自定义 worktree 存放目录（默认 `~/.cache/qoder-mcp/worktrees`）。

## 推荐协作流程（大脑 + 手脚）

1. 让 **Gemini 4 Neon** 先读代码、定方案、拆分子任务。
2. 对 Gemini Neon 说：“调用 `qoder` MCP（可用 `Qwen4-Max` 或 `DeepSeek-V4-Pro`）在独立 worktree 实现模块 A 和模块 B，跑完测试把 diff 给我看。”
3. Gemini Neon 审查返回的 `git_diff`：
   - 有小问题：传回 `resume_session_id` 让 Qoder 在原会话接着修；
   - 验收通过：合并对应 `qoder/<task>` 分支，并调用 `cleanup_qoder_worktree` 清理。
