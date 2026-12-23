# MCP Server（接入其他 AI 软件）

`services/agent/mcp_server.py` 把 `thunder-agentd` 的桌面能力封装成 **MCP（Model Context Protocol）** 工具，走 stdio JSON-RPC，无需第三方依赖，任何支持 MCP 的客户端（Claude Desktop、VS Code Copilot、Cursor、Cherry Studio 等）都能接入。

## 启动

```bash
cd /Users/zzy/code/skyfree
uv run python scripts/mcp_server.py
```

服务从 stdin 读 JSON-RPC、向 stdout 写 JSON-RPC；日志请走 stderr。

## 暴露的工具

| 工具 | 说明 |
|---|---|
| `permissions` | 查询 macOS TCC 权限状态 |
| `screenshot` | 截屏，返回 PNG image content + 元数据 |
| `ax_snapshot` | 读取前台 App（或指定 pid）的无障碍树 |
| `click` | 点击 (x, y)，支持 left/right/middle、clicks |
| `type_text` | 输入文本（支持中文/Unicode） |
| `key` | 按键 + 可选修饰键 |
| `hotkey` | 发送组合键，如 `cmd+shift+s` |
| `scroll` | 滚动 dx/dy，可选先移动到 x,y |
| `drag` | 从 (from_x, from_y) 拖到 (to_x, to_y) |
| `open_app` | 按 bundle id 打开并激活 App |
| `ax_press` | 按 `ax_snapshot` 的 element_id 触发 AXPress |
| `ax_set_value` | 设置 AX 元素的值 |
| `wait` | 等待毫秒 |

## 客户端配置示例

### VS Code / Copilot（`mcp.json`）

```json
{
  "servers": {
    "skyfree": {
      "command": "uv",
      "args": ["run", "python", "/Users/zzy/code/skyfree/scripts/mcp_server.py"],
      "env": {
        "THUNDER_AGENTD_BIN": "/Users/zzy/code/skyfree/native/.build/debug/thunder-agentd"
      }
    }
  }
}
```

### Claude Desktop（`claude_desktop_config.json`）

```json
{
  "mcpServers": {
    "skyfree": {
      "command": "uv",
      "args": ["run", "python", "/Users/zzy/code/skyfree/scripts/mcp_server.py"],
      "env": {
        "THUNDER_AGENTD_BIN": "/Users/zzy/code/skyfree/native/.build/debug/thunder-agentd"
      }
    }
  }
}
```

## 本机未来预测工具（FIM Predictor 1.0）

除桌面控制工具外，MCP 还暴露 `fim_predict`：对当前屏幕连续抓取 `frames` 张截图（建议 8 张，间隔 `interval_ms`），在本地运行 `training/outputs/predictor/fim_predictor_1.0_proto.pt`，返回未来 1 秒的界面变化预测（`change_type` / `component` / `intent` / `time_to_change` / `confidence`），不联网、不执行任何动作，仅作影子参考。

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"fim_predict","arguments":{"frames":8,"interval_ms":120}}}' \
  | uv run python scripts/mcp_server.py
```

说明：当前模型只在 synthetic 合成数据上训练（验证集 joint 0.659），真实屏幕预测结果只用于观察调试，不代表真实世界准确率。

## 手动验证

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"permissions","arguments":{}}}' \
  | uv run python scripts/mcp_server.py
```

## 安全说明

- MCP 客户端获得的是**真实桌面控制能力**，请只接入可信的 AI 客户端。
- 高风险动作（删除、支付、发送等）仍建议由客户端或上层策略做二次确认；原生策略引擎（`services/agent/policy/`）可作为额外一层。
- 需要先完成 macOS 权限授权（屏幕录制、辅助功能、输入监控），见 `docs/permissions.md`。
