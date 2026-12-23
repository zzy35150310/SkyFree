# thunder-agent MCP 接入指南

> 把 thunder-agent 的 macOS 桌面控制能力接入任意支持 **MCP（Model Context Protocol）** 的 AI 软件。
> 传输方式：**stdio**（JSON-RPC 2.0，换行分隔）。无需联网、无需第三方依赖。

---

## 1. 前置条件

1. macOS（已测试 macOS 26 / Apple Silicon）
2. 仓库已构建原生守护进程：

```bash
cd /Users/zzy/code/thunder-agent/native
swift build
```

生成路径：`/Users/zzy/code/thunder-agent/native/.build/debug/thunder-agentd`

3. 已完成系统权限授权（屏幕录制、辅助功能、输入监控、麦克风）：

```bash
cd /Users/zzy/code/thunder-agent
uv run python scripts/permissions_check.py
```

五项均为 `✓` 即可。未授权时按脚本输出的中文引导在「系统设置 → 隐私与安全性」勾选。

---

## 2. 启动命令

```bash
cd /Users/zzy/code/thunder-agent
uv run python scripts/mcp_server.py
```

- 从 `stdin` 读取 JSON-RPC，向 `stdout` 输出 JSON-RPC
- 通过环境变量 `THUNDER_AGENTD_BIN` 可指定 daemon 路径（默认自动查找 `native/.build/debug|release`）

---

## 3. 客户端配置

### 3.1 VS Code / GitHub Copilot（`.vscode/mcp.json` 或用户级 `mcp.json`）

```json
{
  "servers": {
    "thunder-agent": {
      "type": "stdio",
      "command": "uv",
      "args": [
        "run",
        "python",
        "/Users/zzy/code/thunder-agent/scripts/mcp_server.py"
      ],
      "env": {
        "THUNDER_AGENTD_BIN": "/Users/zzy/code/thunder-agent/native/.build/debug/thunder-agentd"
      }
    }
  }
}
```

### 3.2 Claude Desktop（`~/Library/Application Support/Claude/claude_desktop_config.json`）

```json
{
  "mcpServers": {
    "thunder-agent": {
      "command": "uv",
      "args": [
        "run",
        "python",
        "/Users/zzy/code/thunder-agent/scripts/mcp_server.py"
      ],
      "env": {
        "THUNDER_AGENTD_BIN": "/Users/zzy/code/thunder-agent/native/.build/debug/thunder-agentd"
      }
    }
  }
}
```

### 3.3 Cursor（`~/.cursor/mcp.json`）

```json
{
  "mcpServers": {
    "thunder-agent": {
      "command": "uv",
      "args": [
        "run",
        "python",
        "/Users/zzy/code/thunder-agent/scripts/mcp_server.py"
      ],
      "env": {
        "THUNDER_AGENTD_BIN": "/Users/zzy/code/thunder-agent/native/.build/debug/thunder-agentd"
      }
    }
  }
}
```

### 3.4 Cherry Studio / 其他 MCP 客户端

- 类型：`stdio`
- 命令：`uv`
- 参数：`run python /Users/zzy/code/thunder-agent/scripts/mcp_server.py`
- 环境变量：`THUNDER_AGENTD_BIN=/Users/zzy/code/thunder-agent/native/.build/debug/thunder-agentd`

### 3.5 通用命令行调用（任何语言 / 脚本）

```bash
printf '%s\n' \
  '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}' \
  '{"jsonrpc":"2.0","id":2,"method":"tools/list"}' \
  '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"permissions","arguments":{}}}' \
  | uv run python /Users/zzy/code/thunder-agent/scripts/mcp_server.py
```

---

## 4. 工具列表（14 个）

| 工具 | 参数 | 说明 |
|---|---|---|
| `permissions` | 无 | 查询 macOS 权限状态 |
| `screenshot` | `display?`(int, 默认0), `include_cursor?`(bool) | 截屏，返回 `image/png` 内容 + 尺寸元数据 |
| `ax_snapshot` | `pid?`(int), `max_nodes?`(默认300), `max_depth?`(默认8) | 读取前台 App（或 pid）的无障碍树元素列表 |
| `click` | `x`, `y`, `button?`(left/right/middle), `clicks?`(默认1) | 点击全局屏幕坐标（左上原点） |
| `type_text` | `text` | 输入文本（支持中文/Unicode） |
| `key` | `key?` 或 `keycode?`, `modifiers?`(数组) | 按键，如 `key="return"`, `modifiers=["cmd"]` |
| `hotkey` | `accelerator` | 组合键，如 `"cmd+shift+s"`、`"cmd+c"` |
| `scroll` | `dx?`, `dy?`, `x?`, `y?` | 滚动，可先移动到 x,y |
| `drag` | `from_x`, `from_y`, `to_x`, `to_y`, `duration_ms?`(默认300) | 拖拽 |
| `open_app` | `bundle_id` | 打开并激活 App，如 `com.apple.TextEdit` |
| `ax_press` | `element_id` | 触发 AXPress（element_id 来自 ax_snapshot） |
| `ax_set_value` | `element_id`, `text` | 设置 AX 元素的值 |
| `wait` | `ms?`(默认200) | 等待毫秒 |
| `fim_predict` | `frames?`(默认1，建议8), `interval_ms?`, `dt?`, `checkpoint?` | 本地 FIM Predictor 1.0 未来 1 秒界面变化预测（影子参考，不执行动作） |

### 返回格式

- 文本工具返回 `content: [{type:"text", text:"<json>"}]`
- `screenshot` 返回 `content: [{type:"text", text:"<元数据>"}, {type:"image", data:"<base64>", mimeType:"image/png"}]`
- 失败时返回 `isError: true`，`text` 以 `error:` 开头

---

## 5. 给 AI 软件的使用说明（可直接粘贴到系统提示词）

```text
你可以使用 thunder-agent MCP 工具操控这台 macOS 电脑。

推荐流程：
1. 先调用 ax_snapshot 读取当前前台 App 的控件树（有 role/title/frame/element_id）。
2. 能用 AX 元素完成的优先用 ax_press / ax_set_value，不要盲点坐标。
3. 需要视觉确认或 AX 不完整时调用 screenshot 查看屏幕（返回图片）。
4. 需要坐标点击时，坐标以屏幕左上角为原点，单位是点（screenshot 返回的 width/height 即屏幕尺寸）。
5. 打开 App 用 open_app(bundle_id)，如 com.apple.TextEdit、com.apple.Safari、com.apple.calculator。
6. 输入文字用 type_text（支持中文）；按键用 key 或 hotkey。
7. 每步动作后重新 ax_snapshot 或 screenshot 验证结果，不要假设成功。
8. 删除文件、发送消息、支付、安装软件、修改系统设置前必须向用户确认。
9. 遇到权限错误先调用 permissions 检查，并向用户说明缺少哪项权限。
10. 用户开始移动鼠标或键盘时立即停止动作，把控制权交还用户。
```

---

## 6. 常见问题

| 问题 | 解决 |
|---|---|
| `thunder-agentd not found` | 执行 `cd native && swift build`，或设置 `THUNDER_AGENTD_BIN` |
| `permission_denied` | 运行 `uv run python scripts/permissions_check.py`，按引导授权后重启客户端 |
| 截图黑屏/无窗口 | 检查屏幕录制权限；重启发起命令的宿主进程（VS Code/终端） |
| 输入无效 | 检查「辅助功能」和「输入监控」是否已授权；密码框等安全输入会被系统屏蔽 |
| 客户端连不上 | 确认命令是 `uv`，路径为绝对路径；先手动执行 `uv run python scripts/mcp_server.py` 看是否报错 |
| 想改 daemon 路径 | 在客户端配置的 `env` 中设置 `THUNDER_AGENTD_BIN` |

---

## 7. 安全提示

- MCP 客户端获得的是**真实鼠标/键盘/截屏能力**，只接入可信 AI 客户端。
- 建议在客户端侧保留人工确认：删除、发送、支付、安装、改系统设置。
- 仓库内的策略引擎 `services/agent/policy/` 与守护审查 `services/agent/guardian.py` 可作为额外防线。
- 不要把该 MCP 服务暴露到公网；仅本机 stdio 使用。
