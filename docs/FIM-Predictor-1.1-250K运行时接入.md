# SkyFree FIM Predictor 1.1 250K 运行时接入

日期：2026-12-25
范围：把开源模型矩阵中的 **250K**（`motion_250k`，251,453 参数）接入 `runtime/fim_predictor_v1.py` 默认路径，并同步移动端健康检查；不改变模型权重、不改变数据划分、不开启任何执行权限。

## 1. 改了什么

| 项 | 接入前 | 接入后 |
|---|---|---|
| 默认 checkpoint | `training/outputs/predictor/v1_phase5_en/fim_predictor_v1_best.pt`（旧 56K，本地 ignored） | `models/fim-predictor-1.1/fim-predictor-1.1-250k.pt`（仓库内开源权重） |
| 默认 ONNX | `training/outputs/predictor/v1_phase5_en/fim_predictor_v1.onnx` | `models/fim-predictor-1.1/fim-predictor-1.1-250k.onnx` |
| 支持架构 | 仅 `fim_predictor_1.0_structured_gru` | 同时支持 `fim_predictor_1.0_structured_gru` 与 `fim_predictor_1.0_structured_gru_motion` |
| 运行时报告 arch | 固定旧 arch | 以实际加载模型为准；默认 250K 报告 motion arch |
| 移动端 `/api/health` | 旧 proto checkpoint + `training/.../metrics.json` | 250K checkpoint + `models/fim-predictor-1.1/manifest.json`，返回 `tier=250k`、`variant=motion_250k`、`shadow_mode=true`、`predictor_may_execute=false` |
| 安全字段 | `shadow_mode=true`、`authority=observe_only`、`may_execute=false`、`requires_policy_review=true` | 保持不变 |

相关文件：

- `runtime/fim_predictor_v1.py`
- `runtime/fim_runtime_api.py`
- `runtime/tests/test_fim_predictor_phase7.py`
- `services/mobile/server.py`
- `services/mobile/tests/test_mobile_server.py`

## 2. 实测证据

### 2.1 默认 250K 运行（Torch / ONNX 双后端）

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python -m pytest runtime/tests/test_fim_predictor_phase7.py services/mobile/tests/test_mobile_server.py -q -o addopts="" --disable-warnings
```

结果：`15 passed`（runtime 10 + mobile 5）。

默认运行时在 8 帧合成测试画面上的输出（2026-12-25 实测）：

- ONNX：`arch=fim_predictor_1.0_structured_gru_motion`、`backend=onnx`、`model_loaded=true`、`source=.../fim-predictor-1.1-250k.onnx`
- Torch：同 arch、`backend=torch`、`model_loaded=true`、`source=.../fim-predictor-1.1-250k.pt`
- 两者均返回：`shadow_mode=true`、`authority=observe_only`、`may_execute=false`、`requires_policy_review=true`
- `future_state` 8 维、`confidence` 在 `[0,1]`，无异常字段
- `V1PredictorRuntime(backend="auto")` 默认选择 ONNX；ONNX 或模型加载失败时保留 `enabled=false` 回退，不影响主流程

### 2.2 运行时冒烟

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python runtime/predictor_phase7_smoke.py \
  --out-dir training/outputs/predictor/v1_phase7_runtime_250k_eval --repeat 20
```

产物目录：`training/outputs/predictor/v1_phase7_runtime_250k_eval/`（ignored，本地证据，不提交）。

20 次重复的确定性合成测试帧结果（只验证接入与延迟，不代表真实准确率）：

- Torch：`observe_wall_ms_median 2.58ms`、`p95 4.2021ms`、最后一次推理 `3.968ms`
- ONNX Runtime：`observe_wall_ms_median 3.0377ms`、`p95 3.9465ms`、最后一次推理 `2.252ms`
- 两者 `arch=fim_predictor_1.0_structured_gru_motion`，输出一致；`predictor_off` 场景保持关闭回退

### 2.3 移动端健康检查

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python scripts/android_assistant.py --offline --host 0.0.0.0 --port 8765 --quiet
curl -s http://127.0.0.1:8765/api/health
```

返回关键字段：

```json
{
  "ok": true,
  "mode": "offline",
  "fim": {
    "model": "fim-predictor-1.1-250k",
    "tier": "250k",
    "variant": "motion_250k",
    "checkpoint_ready": true,
    "onnx_ready": true,
    "shadow_mode": true,
    "predictor_may_execute": false
  }
}
```

## 3. 指标声明（不变）

- 默认 250K 仍是 **synthetic-only 预览模型**：`joint_acc 0.265`、`val_loss 3.955067`、`time_mae 0.262725`（synthetic val 200，10 轮筛选），不是真实世界准确率。
- 真实人工标注仍为 **0**；OOD/空白高置信误报与置信度校准尚未解决，整体审查仍为 **NO-GO**。
- 本次接入只改变“默认加载哪个权重”，不改变安全边界：保持 **Shadow Mode / observe_only**，`predictor_may_execute=false`，不产生任何执行动作。
- 运行时默认已是 250K，但**不意味着**可以直接上线执行；仍需真实人工标注评测、OOD 校准与 PolicyEngine 审核。