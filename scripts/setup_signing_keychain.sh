#!/usr/bin/env bash
# 创建 SkyFree 本地签名证书（只需运行一次）
#
# 为什么需要：adhoc 签名没有稳定身份，二进制每次重新打包 cdhash 都会变，
# macOS 会把你之前在「系统设置 → 隐私与安全性」里给的辅助功能 / 屏幕录制
# 权限当作别的 App 而悄悄作废。改用固定证书签名后，只要证书还在，
# `build_dmg.sh` 每次打出来的包指定要求（designated requirement）都一样，
# 权限只授权一次即可跨版本保留。
#
# 证书放在独立钥匙串 ~/Library/Keychains/skyfree-signing.keychain-db（密码 skyfree），
# 这样 codesign 取私钥时不会弹登录钥匙串密码框。
set -euo pipefail

KC="${SKYFREE_SIGN_KEYCHAIN:-$HOME/Library/Keychains/skyfree-signing.keychain-db}"
PW="${SKYFREE_SIGN_KEYCHAIN_PASSWORD:-skyfree}"
CN="SkyFree Local Signer"

if [ -f "$KC" ] && security find-identity -p codesigning "$KC" 2>/dev/null | grep -qF "\"$CN\""; then
    echo "[signing] 证书已存在: $KC"
else
    TMP="$(mktemp -d)"
    trap 'rm -rf "$TMP"' EXIT
    openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
        -keyout "$TMP/key.pem" -out "$TMP/cert.pem" -subj "/CN=$CN" \
        -addext "basicConstraints=critical,CA:FALSE" \
        -addext "keyUsage=critical,digitalSignature" \
        -addext "extendedKeyUsage=critical,codeSigning" 2>/dev/null
    openssl pkcs12 -export -out "$TMP/id.p12" -inkey "$TMP/key.pem" -in "$TMP/cert.pem" -passout "pass:$PW"
    rm -f "$KC"
    security create-keychain -p "$PW" "$KC"
    security unlock-keychain -p "$PW" "$KC"
    security import "$TMP/id.p12" -k "$KC" -P "$PW" -T /usr/bin/codesign -T /usr/bin/security
    security set-key-partition-list -S apple-tool:,apple:,codesign: -s -k "$PW" "$KC" >/dev/null
    echo "[signing] 已创建本地签名证书: $KC"
fi

# 加入用户钥匙串搜索列表，codesign 才能按名字找到它
if ! security list-keychains -d user | grep -qF "$KC"; then
    EXISTING="$(security list-keychains -d user | sed -e 's/^[[:space:]]*//' -e 's/^"//' -e 's/"$//')"
    # shellcheck disable=SC2086
    security list-keychains -d user -s $EXISTING "$KC"
fi

security unlock-keychain -p "$PW" "$KC" >/dev/null 2>&1 || true
security find-identity -p codesigning "$KC" | grep -F "\"$CN\"" || true
echo "[signing] 完成。以后直接运行 ./scripts/build_dmg.sh 即可，权限授权一次长期有效。"