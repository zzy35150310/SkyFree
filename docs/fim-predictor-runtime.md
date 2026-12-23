# FIM Predictor 1.0 运行时接入（影子模式）

## 已接入位置

| 位置 | 行为 |
|---|---|
| `runtime/fim_predictor_runtime.py` | `FuturePredictor.observe(image)`：整屏缩 64×64 灰度、保留最近 8 帧、懒加载 `training/outputs/predictor/fim_predictor_1.0_proto.pt`，输出未来 1 秒预测 |
| `runtime/fim_ondemand.py` | `OnDemandVideoAdapter(..., predictor=...)` 在每次 `digest()` 时顺带跑未来预测；摘要追加 `预测1s后：change=… component=… intent=… 约…s conf=…（影子模式，仅参考）`，结果放在 `video.future` |
| `services/agent/general_runner.py` | 默认 `use_predictor=True`，与按需 FIM v2 一起运行；`--no-predictor` 关闭，`--predictor-checkpoint` 指定权重 |
| `services/agent/mcp_server.py` | MCP 插件新增 `fim_predict` 工具，抓取当前屏幕 `frames` 张（建议 8 张）后返回预测 JSON，供 Claude Desktop / Cursor / VS Code 等 MCP 客户端测试与调用 |

## 约束

- **只做预测参考，不自动执行动作**：输出只进入 planner 的 `video_summary` 文本，不改变安控/确认/执行链路。
- **不常驻、无后台线程、不额外截屏**：只在 `RealObserver.observe()` 已有的那张截图上推理；MCP `fim_predict` 是显式调用时才抓图。
- **模型数据声明**：当前 checkpoint 是 synthetic 合成数据训练的原型（验证集 joint_acc 0.659、state_mse 0.1111），真实屏幕准确率尚未验证。真实结果默认关闭决策权限。
- **降级**：checkpoint 缺失/预测异常时只返回 `error` 字段，不影响 FIM v2 与任务主流程。

## 实测（2026-12-23，真实 MCP stdio 插件 + 本机屏幕）

真实调用 `scripts/mcp_server.py` → `tools/call fim_predict {frames:8, interval_ms:120}`：

- `initialize` 返回 `skyfree 0.1.0`；`tools/list` 共 16 个工具（含 `fim_predict`）
- 真实截屏 8 张（1408×881，display 0）
- `model_loaded=true`，`history_frames=8`，单次推理 `latency_ms=1.584`
- 本次返回：`change_type=focus component=unknown intent=click time_to_change=0.68s confidence=0.369`（低置信度，符合未在真实屏幕数据上训练的预期）

## 测试

```bash
.venv/bin/python -m pytest runtime/tests/test_fim_predictor_runtime.py \
  services/agent/tests/test_fim_ondemand.py services/agent/tests/test_mcp_server.py -q
```
