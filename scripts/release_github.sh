#!/usr/bin/env bash
# 一键发布 SkyFree 到 GitHub Releases。
#
# 规则（以后每次发版都走这个脚本）：
#   1. 每个版本都在 GitHub Releases 留档，旧版本永远不删除；
#   2. 安装包只上传 GitHub，本地 dist/ 只保留最新版，旧版自动清掉，不占电脑空间；
#   3. 本地安装包文件名里的版本号必须和发布版本号一致。
#
# 用法：
#   bash scripts/release_github.sh <版本号> ["发布说明"]
# 示例：
#   VERSION=0.2.0 bash scripts/build_dmg.sh          # 先打包（Android 同理）
#   bash scripts/release_github.sh 0.2.0 "接入新界面"
set -euo pipefail

REPO="zzy35150310/SkyFree-open-skydive"
VERSION="${1:-}"
NOTES="${2:-}"
if [[ -z "$VERSION" ]]; then
  echo "用法: bash scripts/release_github.sh <版本号> [\"发布说明\"]"
  echo "例如: bash scripts/release_github.sh 0.2.0 \"修复若干问题\""
  exit 1
fi
VERSION="${VERSION#v}"
TAG="v${VERSION}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if ! command -v gh >/dev/null 2>&1; then
  echo "缺少 GitHub CLI (gh)，请先安装：brew install gh"
  exit 1
fi
if ! gh auth status >/dev/null 2>&1; then
  echo "GitHub 未登录，请先运行：gh auth login"
  exit 1
fi

# 收集本次要上传的安装包（文件名里带本次版本号）
shopt -s nullglob
ASSETS=()
for f in dist/SkyFree-"${VERSION}".dmg dist/SkyFree-Android-"${VERSION}"-debug.apk dist/SkyFree-"${VERSION}".apk; do
  [[ -f "$f" ]] && ASSETS+=("$f")
done
if [[ ${#ASSETS[@]} -eq 0 ]]; then
  echo "dist/ 里没有找到 ${VERSION} 版本的安装包。"
  echo "请先打包，例如： VERSION=${VERSION} bash scripts/build_dmg.sh"
  echo "当前 dist/ 内容："
  ls -la dist 2>/dev/null || true
  exit 1
fi

# 校验和文件
SUMS="dist/SHA256SUMS-${VERSION}.txt"
shasum -a 256 "${ASSETS[@]}" | sed 's#  dist/#  #' > "$SUMS"
ASSETS+=("$SUMS")

# 提交并推送当前代码
if [[ -n "$(git status --porcelain --untracked-files=no | grep -v '^ M logs/' || true)" ]]; then
  git add -A
  git commit -m "release: SkyFree ${VERSION}" || true
fi
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
git push origin "$BRANCH"

# 创建（或复用）标签
if ! git rev-parse -q --verify "refs/tags/${TAG}" >/dev/null; then
  git tag -a "$TAG" -m "SkyFree ${VERSION}"
fi
git push origin "$TAG" --force

if [[ -z "$NOTES" ]]; then
  NOTES="SkyFree ${VERSION}"
fi
NOTES_FILE="$(mktemp)"
{
  echo "${NOTES}"
  echo
  echo "### 安装包"
  for f in "${ASSETS[@]}"; do
    echo "- \`$(basename "$f")\`"
  done
  echo
  echo "### 校验和（SHA-256）"
  echo '```'
  cat "$SUMS"
  echo '```'
} > "$NOTES_FILE"

if gh release view "$TAG" -R "$REPO" >/dev/null 2>&1; then
  echo "Release ${TAG} 已存在，更新说明并重新上传附件…"
  gh release edit "$TAG" -R "$REPO" --title "SkyFree ${VERSION}" --notes-file "$NOTES_FILE"
  gh release upload "$TAG" "${ASSETS[@]}" -R "$REPO" --clobber
else
  echo "创建 Release ${TAG} 并上传 ${#ASSETS[@]} 个文件…"
  gh release create "$TAG" "${ASSETS[@]}" -R "$REPO" --title "SkyFree ${VERSION}" --notes-file "$NOTES_FILE"
fi
rm -f "$NOTES_FILE"

URL="$(gh release view "$TAG" -R "$REPO" --json url -q .url)"
echo "已发布：${URL}"

# 上传成功后清掉本地旧版本安装包，只保留本次版本
shopt -s nullglob
for f in dist/SkyFree-*.dmg dist/SkyFree-*.apk dist/ThunderAgent-*.dmg dist/SkyFree-Android-*.apk dist/SHA256SUMS-*.txt; do
  base="$(basename "$f")"
  if [[ "$base" != *"${VERSION}"* ]]; then
    rm -f "$f"
    echo "已清理本地旧版：$base"
  fi
done
# 旧名字的 .app 目录是打包中间产物，不需要留
for d in dist/ThunderAgent.app dist/SkyFree.app; do
  [[ -d "$d" ]] && rm -rf "$d" && echo "已清理打包中间目录：$d"
done

echo "完成。GitHub 上所有历史版本都会一直保留，本地只留 ${VERSION}。"