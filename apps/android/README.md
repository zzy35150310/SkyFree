# SkyFree 安卓助手（Capacitor APK 0.1.0）

复用 `services/mobile/web/` 那一套 PWA 页面，用 Capacitor 封装成可安装 APK；APK 只做界面壳，聊天与 250K FIM 状态由 Mac 上的 `scripts/android_assistant.py` 提供。

## 当前产物

- 调试包：`dist/SkyFree-Android-0.1.0-debug.apk`（约 4.1 MB，debug 签名，可直接侧载安装）
- 包名：`com.skyfree.assistant`
- 应用名：`SkyFree 安卓助手`
- 版本：`0.1.0`（versionCode 1）
- 权限：`INTERNET`、`ACCESS_NETWORK_STATE`；允许局域网明文 HTTP（`usesCleartextTraffic=true`）

## 在手机上使用

1. 手机和 Mac 连同一个 Wi-Fi。
2. Mac 上启动本地服务（监听所有网卡）：

   ```bash
   cd /Users/zzy/Desktop/code/thunder-agent
   .venv/bin/python scripts/android_assistant.py --offline --host 0.0.0.0 --port 8765
   ```

   终端会打印 `http://<Mac局域网IP>:8765`；去掉 `--offline` 可走 DeepSeek/Ollama。
3. 安装 APK 后打开：
   - 首次启动会自动弹出「服务器」设置面板；
   - 填入 `http://<Mac局域网IP>:8765`，点「保存并重连」；
   - 顶部出现 `250K 在线` 即表示 Mac 服务和开源 250K FIM 模型已连通；
   - 回到聊天页输入消息即可。之后可随时点右上角「服务器」改地址。

> 模拟器访问宿主机用 `http://10.0.2.2:8765`；真机用 Mac 的局域网 IP。

## 重新构建

环境：macOS、Android Studio 自带 JBR（Java 25）、Android SDK 36 / Build-Tools 35+。

```bash
cd apps/android
npm install
npx cap sync android
cd android
export JAVA_HOME="/Applications/Android Studio.app/Contents/jbr/Contents/Home"
export ANDROID_HOME="$HOME/Library/Android/sdk"
./gradlew assembleDebug
# 产物：apps/android/android/app/build/outputs/apk/debug/app-debug.apk
```

> 如果系统开了本地代理导致 Gradle 下载卡住，可加：
> `export GRADLE_OPTS="-Djava.net.useSystemProxies=false -Dhttp.proxyHost= -Dhttps.proxyHost= -Dhttp.nonProxyHosts=*"`。

## 实测记录（2026-12-25，Android 11 模拟器）

- `adb install -r` 成功；`am start -W -n com.skyfree.assistant/.MainActivity` 启动成功（冷启动约 1.1s）。
- 输入 `http://10.0.2.2:8765` 保存后，顶部状态显示 `250K 在线`，`GET /api/health` 返回 `fim.model=fim-predictor-1.1-250k`、`shadow_mode=true`、`predictor_may_execute=false`。
- 聊天页发送 `hello`，收到预设回复并显示 `模型：canned`。
- 修复了三个实测问题：HTTPS 页面访问 HTTP 服务的混合内容、跨域缺少 CORS 头、以及旧 WebView 不支持 `100dvh` 导致输入框被挤出屏幕。

## 当前边界

- 0.1.0 只提供聊天与健康状态展示，**不提供**远程操控 Mac、截屏上传、任意文件访问。
- 这是 debug 签名测试包；正式分发前需要生成自己的 release keystore 并改为 release 签名。
- 语音输入、实时屏幕状态、DeepSeek/Ollama 正式模型切换留到后续版本。