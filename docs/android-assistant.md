# SkyFree 安卓助手（PWA 0.1.0）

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
