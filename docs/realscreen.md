# 真实屏幕采集链路（macOS）

本模块把真实屏幕采集、帧差分和 FIM 意图预测串成一条可一键运行的链路：

```
native/.build/.../thunder-agentd (ScreenCaptureKit capture RPC)
        │  stdin/stdout JSONL
        ▼
services/agent/adapters/macos.py  MacOSScreenBackend (ScreenBackend 协议)
        │  PIL.Image
        ▼
training/realscreen.py  capture x2 → 保存 PNG → runtime.diff.diff_frames
        │  变化区裁剪
        ▼
training/infer.py  FIM（checkpoint；无 torch 时回退 FIMStub）
        │
        ▼
JSON 报告（尺寸、差分区域、FIM 结果、耗时）
```

## 1. 文件与入口

| 文件 | 作用 |
| --- | --- |
| `services/agent/adapters/macos.py` | `MacOSScreenBackend` 封装 daemon `capture`（支持 `display`、保存路径、返回 PIL Image、可选 base64）；`available()` / `find_agentd_binary()` / `query_permissions()`；可选 `MSSScreenBackend` fallback（不强制依赖 `mss`） |
| `training/realscreen.py` | 两帧采集 → 保存 → `diff_frames` → FIM → 报告；`run_pipeline()` / `capture_frames()` / `load_fim_or_stub()` |
| `scripts/realscreen_demo.py` | 一键运行，打印报告并写入 `logs/realscreen/report.json` |
| `services/agent/tests/test_macos_adapter.py` | mock daemon 测试（无需真实权限） |
| `training/tests/test_realscreen.py` | fake capture 流水线测试 |

运行命令（仓库根目录）：

```bash
swift build --package-path native          # 如尚未构建
uv run python scripts/realscreen_demo.py   # 真实采集
uv run pytest services/agent/tests/test_macos_adapter.py
cd training && uv run pytest tests/test_realscreen.py
```

## 2. 权限说明

daemon 的 `permissions` RPC 返回当前授权快照。本机实测：

```json
{
  "screen_recording": "granted",
  "accessibility": "denied",
  "post_events": "denied",
  "input_monitoring": "denied",
  "microphone": "granted"
}
```

- **屏幕录制（Screen Recording）：已授权** —— `capture` 可以正常采集真实屏幕。
- **辅助功能（Accessibility）：待授权** —— 仅影响 AX 树读取与输入事件注入（`exec` / `ax_snapshot`），不影响本采集链路；需要时在「系统设置 → 隐私与安全性 → 辅助功能」中授权并重启宿主应用。
- 若屏幕录制被拒绝，daemon 返回 `permission_denied`，`MacOSScreenBackend` 会抛出 `MacOSBackendError` 并附带授权指引；`scripts/realscreen_demo.py` 打印中文提示并以非零退出码（2）结束。
- 注意：macOS 的屏幕录制授权绑定在运行 daemon 的宿主进程（终端/IDE）上，更换宿主或重新签名后可能需要重新授权。

## 3. 实测结果

环境：macOS（arm64），`native/.build/debug/thunder-agentd`，显示器 0，无 `pyobjc`/`mss`。

- `capture`（`display=0, format=png, path=...`）返回：
  `{"width":1408,"height":881,"display":0,"mime":"image/png","path":...}`，PNG 大小约 687 KB。
- 一键 demo 输出摘要（2 帧，间隔 0.25s）：
  - 帧尺寸：`1408x881`
  - 帧文件：`logs/realscreen/frame_0.png`、`logs/realscreen/frame_1.png`
  - 差分：`changed=false`、`dhash_hamming=0`、`regions=0`（静态桌面无变化）
  - FIM：根目录 `.venv` 未安装 torch，自动回退 `FIMStub`（`change_type=appear, component=button, intent=click, confidence=0.62`）；在 `training/.venv` 中可通过 `--checkpoint training/checkpoints/fim.pt` 使用真实 checkpoint
  - 耗时：`capture_ms≈958`、`diff_ms≈1.4`、`fim_ms≈1.9`、`total_ms≈961`（首次 daemon 启动包含启动开销）
- 单元测试：`services/agent/tests/test_macos_adapter.py` 6 passed；`training/tests/test_realscreen.py` 4 passed。

## 4. OpenSkydive 参考点与 MIT 声明

参考项目：[OpenSkydive](file:///Users/zzy/Desktop/窗口控制工具/OpenSkydive)（`openskydive/client/desktop/macos.py`）。本仓库仅借鉴了其设计思路，未复制其代码：

1. **macOS 权限模型**：屏幕录制、辅助功能、输入监控、事件注入（Accessibility / Input Monitoring / Screen Recording）需要分别授权，并应在失败时给出明确的权限指引。
2. **权限与能力探测分离**：先查询权限快照/探测可用性，再执行真实采集，避免在无权限时直接失败于底层 API。
3. **后端封装边界**：把平台相关调用封装在独立 backend 中，通过统一协议（本仓库 `ScreenBackend`）暴露给上层流水线。
4. **可选依赖降级**：不强制引入 PyObjC/Quartz 等重依赖，优先使用系统原生能力，缺失时提供清晰的错误与可选 fallback。

OpenSkydive 采用 MIT License：

```
MIT License

Copyright (c) 2026 deongdion

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 5. 风险与限制

- **权限状态依赖宿主进程**：授权变化后需重启 daemon/宿主应用；无屏幕录制权限时采集会以非零退出并提示。
- **静态屏幕无差分**：两帧之间若屏幕无变化，`diff.changed=false`，此时 FIM 输入为整帧裁剪。
- **FIM 回退**：根 `.venv` 无 torch，demo 默认走 `FIMStub`（规则启发式，非训练模型输出）；需要真实预测请在 `training/.venv` 或安装 torch 后指定 checkpoint。
- **多显示器/Retina 缩放**：`display` 为 daemon 的显示器索引，返回像素尺寸可能因缩放与逻辑分辨率不同。
- **daemon 首帧延迟**：首次 `capture` 包含 ScreenCaptureKit 初始化开销（本次约 1s），后续帧明显更快。
- **`mss` fallback 未在本机验证**：当前环境未安装 `mss`，仅提供可选代码路径与缺失时的清晰错误。
