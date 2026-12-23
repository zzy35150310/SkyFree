# 本地帧意图模型 FIM（Frame Intent Model）

FIM 是运行在本机的小型多任务视觉模型：输入屏幕变化区裁剪帧、最近 8 帧时序与 AX（Accessibility）摘要特征，直接输出固定短码意图（不做自然语言长思考），用于桌面 Agent 的极低延迟动作码本。

> **v2 改造（2026-12-20）**：模型换成 残差 + SE + 显式运动差分 架构；训练数据改为「合成 + 真实截图背景合成」混合；运行时默认改为**按需离线推理**（不再常驻 2fps 截屏+持续推理）。

## 1. 输出空间（不变）

| 任务 | 类别 |
| --- | --- |
| `change_type` (9) | none / appear / disappear / text_change / focus / modal / loading / scroll / selection |
| `component` (9) | button / textfield / searchbox / menu / item / link / dialog / canvas / unknown |
| `intent` (8) | idle / type / click / scroll / wait / confirm / dismiss / navigate |
| `confidence` | 0~1 标量：`0.5 * sigmoid(conf_logit) + 0.5 * mean(max softmax prob)` |

对外接口不变：`FIMModel.forward(frame, temporal, ax)` / `predict(...)`，checkpoint 里记录 `arch="fim_v2_res_se_motion"`。

## 2. 输入表示（不变）

- **frame**：`3 x 128 x 128` RGB，变化区裁剪，归一化 `(x/255 - 0.5) / 0.5`。
- **temporal**：`8 x 64 x 64` 灰度，同一裁剪区域的历史帧，归一化同上。
- **ax**：48 维向量（见 `training/synth.py` 的 `AX_LAYOUT`）：组件出现/计数、focused、文本长度/是否变化、modal/loading/scroll/selection、光标、节点数、菜单等。
  - 运行时由 `runtime/fim_ondemand.py:ax_features_from_snapshot()` 从 daemon 的 `ax_snapshot` 近似映射到同一 48 维布局。

## 3. 模型结构（v2 改造，`training/model.py`）

**609,747 参数**（仍远小于 5M 预算），全静态算子（Conv/BN/ReLU/Linear/LayerNorm/AdaptiveAvgPool/interpolate），TorchScript 与 ONNX 可直接导出且数值一致：

```
frame (B,3,128,128) ─┐   motion = frame − upsample(temporal[-1])   ← 模型内部算，对外接口不变
                     ├─► 6ch frame_encoder: Conv(6→32,s2) → ResBlock(32→48) → ResBlock(48→72)
                     │                     → ResBlock(72→104) → GAP(2) → 416
                     │     每个 ResBlock = Conv3-BN-ReLU-Conv3-BN + SE(通道注意力) + 1x1 投影 shortcut
temporal (B,8,64,64) ─┴─► + 通道差 temporal[-1]−temporal[0] → 9ch temporal_encoder:
                            Conv(9→24,s2) → ResBlock(24→40) → ResBlock(40→56) → GAP(2) → 224
ax (B,48) ──────────────► MLP 48→96→96 → 96
                concat(416+224+96=736) → Linear 224 + LayerNorm + ReLU + Dropout(0.15) → Linear 192 + ReLU
                     ├─ change_head     Linear 192→9
                     ├─ component_head  Linear 192→9
                     ├─ intent_head     Linear 192→8
                     └─ confidence_head Linear 192→1
```

相对 v1 的改动：① 显式运动差分输入（frame−prev）；② 时序加首尾差通道；③ 残差 + SE；④ LayerNorm 融合层。

## 4. 数据（v2 改造，`training/synth.py`）

保留原 18 个场景模板与全部标签/确定性逻辑，新增**真实截图背景合成**：

```python
generate_sample(seed, scenario, chinese=False, real_bg_dir=None, bg_pool=None)
generate_dataset(out_dir, n_train, n_val, seed, chinese, overwrite,
                 real_bg_dir=None, real_ratio=0.45, max_bg=80)
```

- `real_bg_dir` 指向真实桌面截图目录（本机用 `logs/general/screenshots/*.png`，共 138 张真实任务截屏；取最多 `max_bg` 张，下采样到宽 480 缓存）。
- 每个使用真实背景的样本：按种子确定性随机裁一块 4:3 区域、随机镜像、亮度/对比度轻微抖动 → 把合成了控件/对话框/页面变化的 9 帧画在真实背景上；标签仍由场景模板精确给出。
- `manifest.json` 记录 `real_bg_dir / real_ratio / real_count`；`meta.bg = "real" | "synth"`。
- 训练集（本次实际生成）：`data/mix_en`（英文 3000 train/500 val，real_ratio 0.45）+ `data/mix_zh`（中文 2400 train/500 val，real_ratio 0.45，STHeiti 中文字体）= **5400 train / 1000 val**；`data/hard_val`（全真实背景 500 张，独立种子，用作困难验证）；`data/val_synth`（纯合成 400 张）。共 ~350MB（gitignore）。

## 5. 训练（`training/train.py`）

```bash
cd training
.venv/bin/python synth.py --out data/synth --n-train 800 --n-val 200 --seed 42   # 旧默认数据仍可用
.venv/bin/python train.py --data-dir data/mix_en,data/mix_zh \
    --epochs 18 --batch-size 64 --lr 3e-3 --device mps --augment \
    --label-smoothing 0.05 --ema-decay 0.995 \
    --out checkpoints/fim.pt --metrics metrics.json
```

- 新增：`label_smoothing=0.05`、**EMA**（decay 0.995、warmup `(1+step)/(10+step)`，评估与保存都用 EMA 权重）、`--data-dir` 支持逗号多目录。
- 数据增强沿用 `augment.py`（亮度/对比度/模糊/JPEG/缩放/遮挡/DPI）。

### 实测结果（MPS，18 epochs，总耗时 1827.7s ≈ 30.5 分钟）

- 训练日志：epoch 1 val joint 0.869 → epoch 5 0.998 → epoch 8 起 1.000；最终 **best epoch 18：change 1.000 / component 1.000 / intent 1.000，joint 1.000，confidence mean 0.978，ECE 0.0219**（`metrics.json`）。

**新旧模型对比（同一验证集，v1 = 旧 checkpoint，v2 = 新 checkpoint）**

| 验证集 | 模型 | change acc | component acc / F1 | intent acc | joint acc | conf mean | ECE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 纯合成 val（400，未参与训练） | v1 旧 | 0.993 | 0.978 / 0.974 | 0.995 | 0.975 | 0.953 | — |
| 纯合成 val（400，未参与训练） | **v2 新** | **1.000** | **1.000 / 1.000** | **1.000** | **1.000** | 0.978 | 0.022 |
| **hard_val：全真实背景合成（500，独立种子）** | v1 旧 | 0.916 | 0.830 / 0.784 | 0.932 | **0.798** | 0.946（过度自信） | — |
| **hard_val：全真实背景合成（500，独立种子）** | **v2 新** | **1.000** | **0.998 / 0.998** | **1.000** | **0.998** | 0.978 | 0.020 |
| 混合验证 mix_en + mix_zh（1000） | v2 新 | 1.000 | 1.000 / 1.000 | 1.000 | 1.000 | 0.978 | 0.022 |

> 说明：hard_val 的「真实背景」是把合成控件画在真实截图裁片上，并非带真值标注的真实操作录屏——它衡量的是域偏移下的鲁棒性提升（v1 在真实背景上掉到 79.8%，v2 提升到 99.8%），不等于真机无标注录屏的绝对准确率；后续仍需按 `docs/fim.md` 旧文第 5 节的真实采集+打标流程补真机标注数据。

## 6. 导出与延迟（`training/export.py` / `bench.py`）

```bash
.venv/bin/python export.py --checkpoint checkpoints/fim.pt --out-dir outputs/export
.venv/bin/python bench.py --checkpoint checkpoints/fim.pt --out outputs/benchmark.json --iters 150
.venv/bin/python eval.py --checkpoint checkpoints/fim.pt --data-dir data/mix_en,data/mix_zh --report outputs/eval_report.json
.venv/bin/python eval.py --checkpoint checkpoints/fim.pt --data-dir data/hard_val --report outputs/eval_report_hard.json
```

- 产物：`outputs/export/fim_weights.pt`（2.5MB）、`fim_torchscript.pt`（2.6MB）、`fim.onnx`（2.5MB）、`export_manifest.json`。
- **ONNX / TorchScript 与 PyTorch 输出数值一致**（4 个输出头 max_abs_diff ≤ 3e-6，`FIMInferencer` 走 checkpoint 与 onnx 结果完全相同）。
- CPU 单帧（batch=1）延迟（`outputs/benchmark.json`）：TorchScript median **2.16ms** / P95 5.50ms；ONNX median **1.57ms** / P95 2.62ms；MPS fp16 median 1.95ms —— 均远低于 30ms 目标。

## 7. 运行时：按需 FIM（v2 默认，`runtime/fim_ondemand.py`）

**问题**：旧的 `ContinuousVideoStream` 是后台线程 2fps 一直截屏 + 一直跑本地模型，SkyFree 跑任务时一直开着一套常驻采样，时间一长会卡。而且它每次分析的是整屏缩略，计算浪费。

**改造（`general_runner.py` 默认行为）**：

- **不常驻、无后台线程、不额外截屏**：不启动 `ContinuousVideoStream`（仍保留，需要时 `--video-stream` 显式开启）。只在 RealObserver 每次观察时（已经截好 1 张图、拿完 AX 快照）工作。
- **一次只分析一小片**：`OnDemandFIM.analyze(image)` 先把图片缩成 160px 宽灰度小图，与上一张做一次像素差（约 160×100 的 numpy 运算）→ 取变化 bbox → 裁剪变化区周围最多 176px 的方形小片 → 缩成 128×128 → 拼 8×64×64 时序（直接复用之前 8 张观察缩略图）→ 调一次 FIM。
- **没变化不推理 / 懒加载**：变化像素占比 < 0.06% 直接跳过，模型都不碰；第一帧只建基准；checkpoint 在第一次「真有变化」时才加载，加载失败也不崩（摘要里标"模型不可用"）。空闲时 CPU/线程都为 0。
- **AX 近似特征**：`AXSnapshotHook` 记下最近一次 `ax_snapshot`，`ax_features_from_snapshot()` 映射到 48 维特征喂给模型；`ScreenCaptureHook` 只记忆最近一次 `capture` 的图，不改行为。
- **接入**：`OnDemandVideoAdapter` 实现 `RealObserver(video=...)` 期望的 `digest(strip_path=...)` 接口，返回 `on_demand=True` 的摘要（不再生成抽帧条图片），日志输出 `[fim] 按需 FIM（只在观察时分析变化小片 128×128，区域 右下，覆盖 0.7%）：change=… component=… intent=… conf=0.78`。
- **CLI**：`python -m services.agent.general_runner --task …`（默认按需 FIM）；`--no-fim` 关闭；`--fim-checkpoint` 指定权重；`--video-stream` 回到旧的常驻连续视频流（`--no-video` 保留兼容，等同默认）。
- 依赖：主仓库 `.venv` 新增 `numpy`、`torch`（SkyFree 侧车用 `.venv/bin/python` 运行，按需加载 FIM 时才有 import；不触发推理时无模型开销）。
- 实测（`services/agent/tests/test_fim_ondemand.py`）：两帧无变化 → 模型调用 0 次、无新线程、每次观察只截 1 张图；第二帧有变化 → 仅推理 1 次且 patch 为 128×128、crop 边长 ≤176（不是整屏）；再次无变化 → 不再推理；第一帧不加载模型、checkpoint 缺失也不崩。
