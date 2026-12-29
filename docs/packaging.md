# macOS 打包与发布指南

本文档覆盖 SkyFree 菜单栏 App（`apps/macos/`）的权限、签名、Hardened Runtime、entitlements、公证与发布流程。

## 1. 应用形态

- 产物：`ThunderAgent.app`（菜单栏 App，`LSUIElement = true`，无 Dock 图标）。
- 最低系统：macOS 14.0。
- 构建：`swift build --package-path apps/macos -c release`，由 `scripts/build_dmg.sh` 组装 `.app` 并生成 DMG。
- 当前 `apps/macos` 为独立 SwiftPM 包，协议层使用本地最小占位客户端；`native/` 就绪后可替换为真实 `thunder-agentd` 通信实现。

## 2. TCC 权限

SkyFree 依赖以下系统隐私权限，均通过 `Info.plist` 用途描述 + 运行时请求/系统设置引导获取：

| 权限 | 用途 | Info.plist key | 系统设置链接 |
|---|---|---|---|
| 辅助功能 | 读取 AX 树、发送点击/键盘事件 | `NSAccessibilityUsageDescription` | `Privacy_Accessibility` |
| 屏幕录制 | ScreenCaptureKit 抓帧与本地差分 | `NSScreenCaptureUsageDescription` | `Privacy_ScreenCapture` |
| 麦克风 | 语音指令（可选） | `NSMicrophoneUsageDescription` | `Privacy_Microphone` |
| 输入监控 | 识别用户接管并暂停 | `NSInputMonitoringUsageDescription` | `Privacy_ListenEvent` |
| Apple Events | 操控其他应用 | `NSAppleEventsUsageDescription` | `Privacy_Automation` |

注意事项：

- TCC 授权与 **Bundle Identifier（`com.thunderagent.menubar`）和代码签名身份** 绑定。更换签名证书或 Bundle ID 会导致已授权权限失效，需要重新授权。
- 屏幕录制/辅助功能授权后通常需要重启 App 才能生效。
- 开发期 ad-hoc 签名（`codesign -s -`）每次重新构建可能改变 CDHash，TCC 可能重复弹窗；建议开发机也使用固定签名身份。
- 不可绕过 TCC，不要尝试使用私有 API 或伪造用途描述；用途描述必须如实说明数据用途。

## 3. 固定签名身份

- 发布必须使用 **Developer ID Application** 证书（`Developer ID Application: <Team Name> (<TEAM_ID>)`）。
- 从钥匙串或 CI Secret 导入 `.p12` 后，使用固定证书名签名，禁止每次随机/临时证书：

```bash
export CODESIGN_IDENTITY="Developer ID Application: Example Corp (ABCDE12345)"
bash scripts/build_dmg.sh
```

- 未设置 `CODESIGN_IDENTITY` 时脚本回退为 ad-hoc 签名（仅用于本地验证，不可分发）。
- 团队内应固定 Bundle ID、Team ID、签名证书与公证凭据，避免 TCC 重置和更新失败。

## 4. Hardened Runtime

使用 Developer ID 分发时必须开启 Hardened Runtime：

```bash
codesign --force --deep --options runtime --timestamp \
  --entitlements apps/macos/Resources/ThunderAgent.entitlements \
  --sign "$CODESIGN_IDENTITY" dist/ThunderAgent.app
```

`scripts/build_dmg.sh` 在 `CODESIGN_IDENTITY != "-"` 时自动启用 `--options runtime --timestamp`。

## 5. Entitlements

`apps/macos/Resources/ThunderAgent.entitlements` 当前包含：

| Entitlement | 说明 |
|---|---|
| `com.apple.security.automation.apple-events` | 发送 Apple Events 操控其他应用 |
| `com.apple.security.device.audio-input` | Hardened Runtime 下访问麦克风 |

说明：

- App 未启用 App Sandbox（桌面操控 Agent 需要 AX/CGEvent/屏幕捕获能力），因此不使用 `com.apple.security.app-sandbox`。
- 仅添加实际使用的 entitlement，最小权限原则；新增能力需同步更新本表与 `Info.plist` 用途描述。
- 屏幕录制与辅助功能由 TCC 控制，不需要专用 entitlement。

## 6. 公证（Notarization）

前置条件：

1. 已使用 Developer ID Application 证书 + Hardened Runtime 签名。
2. 已安装 Xcode Command Line Tools（`xcrun notarytool` / `stapler`）。
3. 凭据只通过环境变量或钥匙串 profile 提供，**绝不写入脚本或仓库**。

方式 A：App 专用密码（CI 推荐注入 Secret）：

```bash
export APPLE_ID="dev@example.com"
export APPLE_TEAM_ID="ABCDE12345"
export APPLE_APP_PASSWORD="xxxx-xxxx-xxxx-xxxx"
bash scripts/notarize.sh dist/ThunderAgent-0.1.0.dmg
```

方式 B：预先保存的 keychain profile：

```bash
xcrun notarytool store-credentials "skyfree-notary" \
  --apple-id "$APPLE_ID" --team-id "$APPLE_TEAM_ID" --password "$APPLE_APP_PASSWORD"
export NOTARYTOOL_KEYCHAIN_PROFILE="skyfree-notary"
bash scripts/notarize.sh dist/ThunderAgent-0.1.0.dmg
```

脚本执行流程：

1. `xcrun notarytool submit <dmg> ... --wait`
2. `xcrun stapler staple <dmg>`
3. `xcrun stapler validate <dmg>`
4. `spctl -a -vv --type open <dmg>`

## 7. 发布 Checklist

- [ ] 更新 `VERSION`（`VERSION=0.1.0 bash scripts/build_dmg.sh`）与版本号。
- [ ] 确认 `Info.plist` 中 Bundle ID、最低系统版本、全部 TCC 用途描述完整准确。
- [ ] 确认 `ThunderAgent.entitlements` 仅包含必需权限。
- [ ] 使用固定 Developer ID Application 证书签名（`CODESIGN_IDENTITY`）。
- [ ] 确认签名启用 Hardened Runtime + `--timestamp`。
- [ ] `codesign --verify --deep --strict --verbose=2 dist/ThunderAgent.app` 通过。
- [ ] 生成 DMG，并在干净机器/新用户下验证首次启动、权限引导与确认卡片。
- [ ] 使用 `scripts/notarize.sh` 公证并装订，`spctl` 验证通过。
- [ ] 验证 DMG 挂载后拖入 Applications 可正常启动，且 Gatekeeper 无拦截。
- [ ] 记录发布版本、签名证书指纹、公证 submission ID 与校验和（`shasum -a 256`）。
- [ ] 不提交任何证书、`.p12`、App 专用密码或 `.env` 文件。

## 8. GitHub Releases 发布规范（所有版本都放 GitHub）

- **仓库**：https://github.com/zzy35150310/SkyFree-open-skydive ，所有历史版本都放在 Releases 页面，**旧版本永久保留、不删除**。
- **本地不留旧版**：安装包只上传 GitHub，本机 `dist/` 只保留最新一版，发新版时自动清理旧安装包和打包中间 `.app` 目录，不占电脑空间。
- **发版命令**（先按版本号打包，再一键发布）：

```bash
VERSION=0.2.0 bash scripts/build_dmg.sh                  # 打包 macOS（Android 同理，产物放 dist/）
bash scripts/release_github.sh 0.2.0 "这次更新了什么"      # 提交代码、推送、打标签、建 Release、上传安装包、清理本地旧版
```

- **已有版本**：`v0.1.0`（2026-12-19 初版 ThunderAgent）、`v0.1.1`（2026-12-26 SkyFree 新版，含安卓调试包）。
- 每个 Release 都附 `SHA256SUMS-<版本>.txt` 校验和文件。
- 本地 `dist/` 在 `.gitignore` 里，安装包只走 Releases，不提交进代码仓库。
