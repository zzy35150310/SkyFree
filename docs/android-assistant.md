# SkyFree 安卓助手（PWA + Capacitor APK 0.1.0）

## 2026-12-25 更新：Capacitor APK 已构建并实测

- 用 `apps/android/` 的 Capacitor 工程直接包装 `services/mobile/web/`，没有另起一套前端代码。
- 调试包：`dist/SkyFree-Android-0.1.0-debug.apk`（包名 `com.skyfree.assistant`，版本 `0.1.0`，约 4.1 MB）。
- 手机端新增「服务器」设置面板：APK 里填 `http://<Mac局域网IP>:8765` 保存后，顶部显示 `250K 在线`；PWA 浏览器访问时保持相对路径，不需要填。
- `/api/health` 已切到 250K：返回 `model=fim-predictor-1.1-250k`、`tier=250k`、`variant=motion_250k`、`shadow_mode=true`、`predictor_may_execute=false`。
- 服务端新增 CORS 头与 `OPTIONS`；Capacitor 改用 `androidScheme=http`，解决 WebView 混合内容与跨域问题。
- Android 11 模拟器实测：APK 安装成功、冷启动约 1.1s、保存地址后显示 `250K 在线`、发送 `hello` 收到 `model=canned` 回复；详见 `apps/android/README.md`。
- 构建与重新打包命令见 `apps/android/README.md`；当前仍是聊天壳，不含远程操控/截屏上传。

## 目标

先把 SkyFree 的助手能力带到安卓手机：**先做可安装 PWA，APK 后续用 Capacitor/WebView 封装**。

## 启动

```bash
.venv/bin/python scripts/android_assistant.py                 # 仅本机 127.0.0.1:8765
.venv/bin/python scripts/android_assistant.py --offline       # 离线预设回复
.venv/bin/python scripts/android_assistant.py --host 0.0.0.0  # 允许同一 Wi-Fi 手机访问
```

## 接口

| 路径 | 说明 |
|---|---|
| `GET /` | 移动端聊天页面（`services/mobile/web/index.html`） |
| `GET /manifest.webmanifest` | PWA 清单（standalone、图标 192/512） |
| `GET /sw.js` | Service Worker（缓存页面壳，`/api/` 不缓存） |
| `GET /api/health` | `{ok, service, version, mode, fim:{checkpoint_ready, metrics}}` |
| `POST /api/chat` | `{message, session?}` → `{ok, reply, model, errors}`；400 校验、400 无效 JSON |

## 聊天后端

- 非离线模式复用 `services.agent.chat.chat`：DeepSeek（有 key）→ 本地 Ollama → 预设回复
- `--offline` 直接走预设回复，不发起任何网络请求
- 手机端 `localStorage` 保存最近 40 条对话，支持清空

## 安全与限制

- 默认只监听 `127.0.0.1`；`--host 0.0.0.0` 会把聊天接口暴露到局域网，请只在可信家庭 Wi-Fi 使用
- 当前只提供聊天助手，不提供远程桌面操作、截屏上传或任意文件访问
- 静态资源做了目录穿越校验，`/api/` 未知路径返回 404
- Windows 版仍缺：现有原生 daemon 基于 macOS ScreenCaptureKit / Accessibility / CGEvent，Windows 需要独立原生层；本轮先推进安卓助手

## 实测（2026-12-23）

- 启动 `scripts/android_assistant.py --offline --quiet`，`GET /api/health` 返回 `ok=true`、`mode=offline`、`fim.checkpoint_ready=true`、`joint_acc=0.659`
- `GET /` 返回标题 `SkyFree 安卓助手`；manifest 为 `standalone`，图标 `192x192 / 512x512`
- `POST /api/chat {"message":"你是谁？"}` 返回 SkyFree 预设回复，`model=canned`
- 单测：`services/mobile/tests/test_mobile_server.py` 5 项通过
