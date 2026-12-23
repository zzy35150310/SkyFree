# SkyFree 安卓助手

当前阶段先做 **可安装的 PWA 移动端助手**，APK 随后再包。

## 已实现（0.1.0）

- 响应式聊天界面（中文、深色/浅色自适应、安全区适配）
- PWA：`manifest.webmanifest` + Service Worker + 192/512 图标，可“添加到主屏幕”
- 本地 Python 服务：`scripts/android_assistant.py`
  - `GET /api/health`：服务状态 + FIM checkpoint 是否就绪
  - `POST /api/chat`：复用 `services.agent.chat`（DeepSeek → Ollama → 离线预设回复）
- 离线模式：`--offline` 只使用本地预设回复，适合先验证手机端界面

## 在安卓手机试用

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python scripts/android_assistant.py --host 0.0.0.0 --port 8765
```

1. 手机和 Mac 连同一个 Wi-Fi
2. 安卓 Chrome 打开终端里显示的 `http://<Mac局域网IP>:8765`
3. Chrome 菜单 → **添加到主屏幕**，桌面就会出现 SkyFree 图标（PWA 版，无需 APK）
4. 想纯离线测试：加 `--offline`

## APK 路线（后续）

- 方案 A：Capacitor 包装 `services/mobile/web`，保留对 Mac 本地服务的 HTTP 访问；APK 内置 UI 壳，数据走局域网
- 方案 B：把聊天后端也搬到 Android（Termux / Chaquopy），完全离线
- 当前未生成 APK；先确认 PWA 交互与聊天体验
