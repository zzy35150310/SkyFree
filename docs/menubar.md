# Thunder Agent 菜单栏 App

`apps/macos` 是 Thunder Agent 的 macOS 菜单栏客户端（SwiftUI + SwiftPM），通过 stdin/stdout JSONL 与 `native` 中的 `thunder-agentd` 通信。

## 构建与运行

```bash
cd apps/macos
swift build
swift test
```

直接运行（开发模式）：

```bash
cd apps/macos
swift run ThunderAgentMenuBar
```

Headless CLI 自检（不需要图形界面）：

```bash
cd apps/macos
swift build
.build/debug/ThunderAgentMenuBar --selftest   # ping + permissions
.build/debug/ThunderAgentMenuBar --demo       # 额外执行计算器 12*34 动作序列
```

打包 DMG（adhoc 签名）：

```bash
./scripts/build_dmg.sh
# 输出: dist/ThunderAgent-<VERSION>.dmg
```

## daemon 路径解析

`DaemonClient` 按以下顺序查找 `thunder-agentd`：

1. 环境变量 `THUNDER_AGENTD_BIN`
2. 当前目录或可执行文件上级目录中的 `native/.build/debug/thunder-agentd`
3. `native/.build/release/thunder-agentd`
4. `/usr/local/bin/thunder-agentd`

找不到时会记录日志并定期重试；运行中的 daemon 崩溃或退出后会按指数退避自动重启（0.5s 起，最多 5s），并把挂起请求以错误返回。

## 与 daemon 通信

- 传输：子进程 `stdin` 写入请求（每行一个 JSON），`stdout` 读取响应与事件（每行一个 JSON），`stderr` 写入日志。
- 请求：`{"id":"req-1","type":"ping","params":{...}}`
- 响应：`{"id":"req-1","ok":true,"result":{...}}` 或 `{"id":"req-1","ok":false,"error":{"code":"...","message":"..."}}`
- 事件：`{"type":"event","event":"permission_changed","data":{...},"ts":...}`
- 每个请求有独立超时（默认 10 秒），超时后返回 `DaemonClientError.timeout`。
- 已封装的请求：`ping`、`permissions`、`exec`、`cancel`、`hotkey`（register/unregister/list）、`stream_start`、`stream_stop`。

UI 中的“运行演示任务”通过 `exec` 依次执行：打开计算器 (`open_app com.apple.calculator`) → `wait` → `escape` → `type "12*34"` → `key "="`，并在“日志”窗口显示每步结果。

## 权限

App 会调用 daemon 的 `permissions` 获取权限快照（`accessibility`、`screen_recording`、`microphone`、`input_monitoring`、`post_events`），失败时回退到本地 TCC 查询。若权限未授予，可在“权限引导”窗口点击“请求”或“系统设置”，授权后点击“刷新状态”。

DMG 的 `Info.plist` 已包含以下权限描述：

- `NSAccessibilityUsageDescription`
- `NSScreenCaptureUsageDescription`
- `NSMicrophoneUsageDescription`
- `NSAppleEventsUsageDescription`
- `NSSpeechRecognitionUsageDescription`
- `NSInputMonitoringUsageDescription`

## 已知限制

- 成本/步数 HUD 目前为占位（固定显示 0），尚未接入真实 token/费用统计。
- 确认卡片提供 `AppState.presentConfirm(_:)` / `resolveConfirm(allow:)` API 和占位 UI；允许一次目前只更新本地状态，未与实际工具调用绑定。
- 全局热键在 daemon 连接后尝试通过 `hotkey` 注册（`alt+cmd+period` 暂停/继续、`alt+cmd+shift+esc` 急停），失败时保留 `HotkeyPlaceholder` 占位说明。
- 屏幕流 (`stream_start`) 与 AX 快照仅封装了协议接口，尚未接入 UI。
- 计算器结果依赖系统计算器对合成键盘事件的响应；不同系统版本可能有差异。
- adhoc 签名的 App 在 Gatekeeper 下首次打开可能需要右键“打开”。
