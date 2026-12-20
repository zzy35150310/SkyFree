#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_NAME="SkyFree"
EXECUTABLE="SkyFree"
BUNDLE_ID="com.skyfree.app"
VERSION="${VERSION:-0.1.0}"
DIST_DIR="$ROOT/dist"
APP_DIR="$DIST_DIR/$APP_NAME.app"
STAGING_DIR="$DIST_DIR/dmg-staging"
DMG_PATH="$DIST_DIR/${APP_NAME}-${VERSION}.dmg"
ENTITLEMENTS="$ROOT/apps/macos/Resources/ThunderAgent.entitlements"
# Prefer a stable local signing identity ("SkyFree Local Signer") when it exists
# in ~/Library/Keychains/skyfree-signing.keychain-db: ad-hoc signatures change
# their cdhash on every build, so macOS silently drops every previously granted
# TCC permission (Accessibility, Screen Recording, ...) after each rebuild. A
# certificate-backed signature keeps the same designated requirement forever,
# so System Settings grants stick. The signing key lives in its own password-
# protected keychain (password: skyfree) so codesign never pops a login-keychain
# password dialog.
SIGN_KEYCHAIN="${SKYFREE_SIGN_KEYCHAIN:-$HOME/Library/Keychains/skyfree-signing.keychain-db}"
SIGN_KEYCHAIN_PASSWORD="${SKYFREE_SIGN_KEYCHAIN_PASSWORD:-skyfree}"
if [ -n "${CODESIGN_IDENTITY:-}" ]; then
    SIGN_IDENTITY="$CODESIGN_IDENTITY"
elif [ -f "$SIGN_KEYCHAIN" ] && security find-identity -p codesigning "$SIGN_KEYCHAIN" 2>/dev/null | grep -qF '"SkyFree Local Signer"'; then
    SIGN_IDENTITY="SkyFree Local Signer"
    security unlock-keychain -p "$SIGN_KEYCHAIN_PASSWORD" "$SIGN_KEYCHAIN" >/dev/null 2>&1 || true
else
    SIGN_IDENTITY="-"
fi

cleanup() {
    rm -rf "$STAGING_DIR"
}
trap cleanup EXIT

echo "[build_dmg] 构建 Swift 可执行文件（release）..."
swift build --package-path "$ROOT/apps/macos" -c release --product "$EXECUTABLE"
BIN_PATH="$(swift build --package-path "$ROOT/apps/macos" -c release --product "$EXECUTABLE" --show-bin-path)/$EXECUTABLE"

if [ ! -f "$BIN_PATH" ]; then
    echo "[build_dmg] 未找到可执行文件: $BIN_PATH" >&2
    exit 1
fi

echo "[build_dmg] 组装 .app bundle..."
rm -rf "$APP_DIR" "$STAGING_DIR"
mkdir -p "$APP_DIR/Contents/MacOS" "$APP_DIR/Contents/Resources"
cp "$BIN_PATH" "$APP_DIR/Contents/MacOS/$EXECUTABLE"
chmod +x "$APP_DIR/Contents/MacOS/$EXECUTABLE"
if [ -f "$ROOT/apps/macos/Resources/AppIcon.icns" ]; then
    cp "$ROOT/apps/macos/Resources/AppIcon.icns" "$APP_DIR/Contents/Resources/AppIcon.icns"
fi

echo "[build_dmg] 构建并打包原生守护进程..."
swift build --package-path "$ROOT/native" -c release --product thunder-agentd
NATIVE_BIN="$(swift build --package-path "$ROOT/native" -c release --product thunder-agentd --show-bin-path)/thunder-agentd"
# Bundle the daemon as a symlink to the main SkyFree executable (multi-call
# binary) so it shares the app's TCC identity; a separate copy would need its
# own Screen Recording + Accessibility grants in System Settings.
rm -f "$APP_DIR/Contents/Resources/thunder-agentd"
ln -s ../MacOS/$EXECUTABLE "$APP_DIR/Contents/Resources/thunder-agentd"
if [ -f "$(swift build --package-path "$ROOT/native" -c release --show-bin-path)/thunder-voice" ]; then
    cp "$(swift build --package-path "$ROOT/native" -c release --show-bin-path)/thunder-voice" "$APP_DIR/Contents/Resources/thunder-voice"
    chmod +x "$APP_DIR/Contents/Resources/thunder-voice"
fi

cat > "$APP_DIR/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleDevelopmentRegion</key>
    <string>zh_CN</string>
    <key>CFBundleDisplayName</key>
    <string>SkyFree</string>
    <key>CFBundleExecutable</key>
    <string>$EXECUTABLE</string>
    <key>CFBundleIconFile</key>
    <string>AppIcon</string>
    <key>CFBundleIdentifier</key>
    <string>$BUNDLE_ID</string>
    <key>CFBundleInfoDictionaryVersion</key>
    <string>6.0</string>
    <key>CFBundleName</key>
    <string>$APP_NAME</string>
    <key>CFBundlePackageType</key>
    <string>APPL</string>
    <key>CFBundleShortVersionString</key>
    <string>$VERSION</string>
    <key>CFBundleVersion</key>
    <string>$VERSION</string>
    <key>LSMinimumSystemVersion</key>
    <string>14.0</string>
    <key>LSUIElement</key>
    <false/>
    <key>NSHighResolutionCapable</key>
    <true/>
    <key>NSPrincipalClass</key>
    <string>NSApplication</string>
    <key>NSAccessibilityUsageDescription</key>
    <string>SkyFree 需要辅助功能权限来读取界面元素并发送点击与键盘事件。</string>
    <key>NSScreenCaptureUsageDescription</key>
    <string>SkyFree 需要屏幕录制权限来捕获屏幕帧并执行本地帧差分。</string>
    <key>NSMicrophoneUsageDescription</key>
    <string>SkyFree 需要使用麦克风来接收语音指令（可选）。</string>
    <key>NSAppleEventsUsageDescription</key>
    <string>SkyFree 需要发送 Apple Events 来操控其他应用。</string>
    <key>NSSpeechRecognitionUsageDescription</key>
    <string>SkyFree 需要使用语音识别来解析可选的语音指令。</string>
    <key>NSInputMonitoringUsageDescription</key>
    <string>SkyFree 需要输入监控权限来识别用户接管并暂停自动操作。</string>
</dict>
</plist>
PLIST

printf 'APPL????' > "$APP_DIR/Contents/PkgInfo"

echo "[build_dmg] 代码签名（identity: ${SIGN_IDENTITY}）..."
if [ "$SIGN_IDENTITY" = "-" ]; then
    codesign --force --deep --sign - "$APP_DIR"
elif security find-identity -v -p codesigning 2>/dev/null | grep -qF "\"$SIGN_IDENTITY\""; then
    if [ ! -f "$ENTITLEMENTS" ]; then
        echo "[build_dmg] 缺少 entitlements 文件: $ENTITLEMENTS" >&2
        exit 1
    fi
    codesign --force --deep --options runtime --timestamp \
        --entitlements "$ENTITLEMENTS" \
        --sign "$SIGN_IDENTITY" "$APP_DIR"
else
    # 本地自签名证书（系统未信任）：不加 hardened runtime 与时间戳，仅用于给 TCC 一个跨版本稳定的身份
    codesign --force --deep --keychain "$SIGN_KEYCHAIN" --sign "$SIGN_IDENTITY" "$APP_DIR"
fi
codesign --verify --deep --strict --verbose=2 "$APP_DIR"

echo "[build_dmg] 创建 DMG..."
mkdir -p "$STAGING_DIR"
cp -R "$APP_DIR" "$STAGING_DIR/"
ln -s /Applications "$STAGING_DIR/Applications"
hdiutil create \
    -volname "SkyFree" \
    -srcfolder "$STAGING_DIR" \
    -ov \
    -format UDZO \
    "$DMG_PATH"

echo "[build_dmg] 完成: $DMG_PATH"
