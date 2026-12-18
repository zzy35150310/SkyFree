# macOS 权限与执行器说明

本文档说明 Thunder Agent 真实 macOS 执行器（`services/agent/adapters/macos_exec.py` + `thunder-agentd`）所需的 TCC 权限、检查与重置方式、固定签名策略以及安全输入模式限制。

> 设计参考：OpenSkydive（MIT License，`openskydive/client/executor.py` 与 `desktop/macos.py`）中的 epoch 取消、合成事件标记与 macOS 权限处理思路；本仓库为独立实现，声明保留在 `services/agent/adapters/macos_exec.py` 文件头。

## 1. 权限用途

| 权限 | daemon 字段 | 用途 | 缺失时影响 |
|---|---|---|---|
| 辅助功能 | `accessibility` | 读取 AX 树、执行 `ax_press` / `ax_set_value`、发送合成事件 | 返回结构化 `permission_denied`；AX 动作不可用 |
| 发送事件 | `post_events` | `CGEventPost` 发送点击/拖拽/键盘/滚轮事件 | 点击/键盘类动作返回 `permission_denied`（否则系统静默丢弃事件） |
| 屏幕录制 | `screen_recording` | `capture` / `stream_start` 抓取屏幕帧 | 抓帧失败 `permission_denied` |
| 输入监控 | `input_monitoring` | 监听真实用户输入，用于用户接管检测与热键 | 事件监听/热键不可用 |
| 麦克风 | `microphone` | 语音指令（可选） | 语音功能不可用，不影响动作执行 |

`MacOSActionBackend` 在发送 `exec` 前会通过 `permissions` 请求做预检：

- `click / double_click / right_click / drag / type / key / hotkey / scroll` 需要 `accessibility` + `post_events`；
- `ax_press / ax_set_value` 需要 `accessibility`；
- `open_app / wait` 不做输入权限预检。

权限缺失时 `execute()` **不抛异常**，而是返回结构化结果：

```json
{
  "ok": false,
  "backend": "macos",
  "error": {
    "code": "permission_denied",
    "message": "missing macOS permission(s): accessibility, post_events",
    "missing": ["accessibility", "post_events"],
    "permissions": { "...": "..." },
    "hints": [
      {
        "permission": "accessibility",
        "name": "辅助功能",
        "command": "open \"x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility\"",
        "hint": "系统设置 → 隐私与安全性 → 辅助功能，勾选运行 thunder-agentd 的终端/应用"
      }
    ]
  },
  "error_code": "permission_denied",
  "message": "missing macOS permission(s): accessibility, post_events"
}
```

其它结构化错误码：`invalid_request`（动作非法/字段缺失）、`cancelled`（epoch 过期或 daemon 取消）、`timeout`（超时并尝试重启 daemon）、`daemon_unavailable`（daemon 缺失/崩溃/重启次数耗尽）、以及 daemon 透传的 `not_found` / `action_failed` 等。

## 2. 检查权限

```bash
# 查看当前权限状态；全部必需权限就绪时退出码 0，否则 1；daemon 不可用为 2
uv run python scripts/permissions_check.py

# 指定 daemon 二进制
uv run python scripts/permissions_check.py --bin native/.build/debug/thunder-agentd

# 触发系统权限申请弹窗
uv run python scripts/permissions_check.py --request

# 仅输出原始 JSON
uv run python scripts/permissions_check.py --json
```

必需权限：`screen_recording`、`accessibility`、`post_events`、`input_monitoring`。`microphone` 仅提示、不影响退出码。

## 3. 申请与重置命令

打开对应系统设置面板：

```bash
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility"
open "x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent"
open "x-apple.systempreferences:com.apple.preference.security?Privacy_ScreenCapture"
open "x-apple.systempreferences:com.apple.preference.security?Privacy_Microphone"
```

也可以让 daemon 发起系统提示：

```bash
printf '{"id":"1","type":"permissions","params":{"request":true}}\n' | native/.build/debug/thunder-agentd
```

重置授权（TCC 按「宿主 App + 代码签名」记录）：

```bash
# 重置辅助功能（同时影响 post_events）
tccutil reset Accessibility com.thunderagent.menubar
# 终端/IDE 内运行 daemon 时，授权记在宿主 App 上，例如：
# tccutil reset Accessibility com.apple.Terminal
# tccutil reset Accessibility com.microsoft.VSCode

tccutil reset ListenEvent com.thunderagent.menubar
tccutil reset ScreenCapture com.thunderagent.menubar
tccutil reset Microphone com.thunderagent.menubar
```

授权变更后通常需要重启 `thunder-agentd` 或宿主终端/IDE 才会生效。

## 4. 固定签名，避免重编译重置权限

TCC 授权绑定 **Bundle Identifier + 代码签名要求（designated requirement / CDHash）**。开发期如果每次构建都用 ad-hoc 签名（`codesign -s -`），CDHash 会变化，macOS 会把每次新构建视为新程序，导致权限反复失效或重复弹窗。

推荐做法：

1. 在钥匙串中创建并固定使用一个本地代码签名证书（或发布用 Developer ID Application 证书），设置固定标识符：

```bash
export CODESIGN_IDENTITY="Developer ID Application: Example Corp (ABCDE12345)"
# 本地开发可用固定自签名证书名，例如 "Thunder Agent Dev"
codesign --force --sign "$CODESIGN_IDENTITY" \
  --identifier com.thunderagent.daemon \
  native/.build/debug/thunder-agentd
codesign -dv --verbose=4 native/.build/debug/thunder-agentd
```

2. 每次 `swift build` 重新生成二进制后，用**同一证书、同一 identifier** 重新签名，再启动 daemon；不要删除钥匙串中的证书或更换 Bundle ID。
3. 菜单栏 App 使用固定 `com.thunderagent.menubar` 与同一签名身份（详见 `docs/packaging.md`）。
4. 检查当前签名与要求：

```bash
codesign -dv --verbose=4 native/.build/debug/thunder-agentd
codesign -d -r - native/.build/debug/thunder-agentd
```

注意：TCC 仍可能因系统升级、手动重置或证书吊销而要求重新授权；这是系统安全行为，不应尝试绕过。

## 5. 安全输入模式说明

macOS 的 **Secure Keyboard Entry / 安全输入模式**（密码输入框、锁屏、登录窗口、终端勾选「安全键盘输入」等）会启用 `IsSecureEventInputEnabled()`：

- 系统会阻止/丢弃合成键盘与鼠标事件（`CGEventPost`），并限制 AX 读取敏感窗口内容；
- 这是内核/TCC 级保护，**不能也不应绕过**；
- 在此模式下，`exec` 可能超时、无效果或返回 `action_failed`，`ax_snapshot` 可能缺少节点；
- 处理方式：提示用户退出安全输入（例如在终端菜单取消「安全键盘输入」、关闭密码弹窗/锁屏）后重试；
- daemon 在合成事件上写入 `kCGEventSourceUserData = 0x5448554E`（"THUN"）标记，用于与真实用户输入区分，避免事件监听把自身合成事件当成用户接管。

## 6. 当前机器实测状态

检查时间：2026-12-18（本机开发环境）

命令与输出摘要：

```text
$ uv run python scripts/permissions_check.py
thunder-agentd: /Users/zzy/code/thunder-agent/native/.build/debug/thunder-agentd
macOS 权限状态：
  ✓ 屏幕录制 (screen_recording): granted (已授权)
  ✗ 辅助功能 (accessibility): denied (未授权)
  ✗ 发送事件 (post_events): denied (未授权)
  ✗ 输入监控 (input_monitoring): denied (未授权)
  ✓ 麦克风 (microphone): granted (已授权)
...
结果：3 项必需权限未就绪（退出码 1）
```

原始快照：

```json
{
  "microphone": "granted",
  "input_monitoring": "denied",
  "screen_recording": "granted",
  "accessibility": "denied",
  "post_events": "denied"
}
```

当前状态下：抓屏与麦克风可用；`MacOSActionBackend` 执行点击/键盘/AX 动作会返回结构化 `permission_denied`（不会崩溃），`wait` 等无需输入权限的动作仍可执行。需在「系统设置 → 隐私与安全性 → 辅助功能」为运行 `thunder-agentd` 的宿主（终端/IDE/已签名 App）授权，并为「输入监控」授权后再验证真实输入动作。
