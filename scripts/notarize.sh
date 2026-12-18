#!/usr/bin/env bash
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "用法: $0 <path-to-dmg>" >&2
    echo "凭据环境变量: NOTARYTOOL_KEYCHAIN_PROFILE 或 APPLE_ID + APPLE_TEAM_ID + APPLE_APP_PASSWORD" >&2
    exit 1
fi

DMG="$1"
if [ ! -f "$DMG" ]; then
    echo "[notarize] 文件不存在: $DMG" >&2
    exit 1
fi

if ! command -v xcrun >/dev/null 2>&1; then
    echo "[notarize] 未找到 xcrun，请在 macOS 上运行。" >&2
    exit 1
fi

if [ -n "${NOTARYTOOL_KEYCHAIN_PROFILE:-}" ]; then
    echo "[notarize] 使用 keychain profile: $NOTARYTOOL_KEYCHAIN_PROFILE"
    xcrun notarytool submit "$DMG" \
        --keychain-profile "$NOTARYTOOL_KEYCHAIN_PROFILE" \
        --wait
else
    : "${APPLE_ID:?请设置 APPLE_ID（Apple Developer 账号邮箱）}"
    : "${APPLE_TEAM_ID:?请设置 APPLE_TEAM_ID（Team ID）}"
    : "${APPLE_APP_PASSWORD:?请设置 APPLE_APP_PASSWORD（App 专用密码，不要使用账号密码）}"

    echo "[notarize] 使用 APPLE_ID / APPLE_TEAM_ID / APPLE_APP_PASSWORD 提交公证..."
    xcrun notarytool submit "$DMG" \
        --apple-id "$APPLE_ID" \
        --team-id "$APPLE_TEAM_ID" \
        --password "$APPLE_APP_PASSWORD" \
        --wait
fi

echo "[notarize] 装订公证票据..."
xcrun stapler staple "$DMG"
xcrun stapler validate "$DMG"

echo "[notarize] Gatekeeper 验证..."
spctl -a -vv --type open "$DMG"

echo "[notarize] 完成: $DMG"
