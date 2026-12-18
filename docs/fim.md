# 本地帧意图模型 FIM（Frame Intent Model）

FIM 是运行在本机的小型多任务视觉模型：输入 24fps 屏幕变化区裁剪帧、最近 8 帧时序与 AX（Accessibility）摘要特征，直接输出固定短码意图（不做自然语言长思考），用于桌面 Agent 的极低延迟动作码本。

## 1. 输出空间

| 任务 | 类别 |
| --- | --- |
| `change_type` (9) | none / appear / disappear / text_change / focus / modal / loading / scroll / selection |
| `component` (9) | button / textfield / searchbox / menu / item / link / dialog / canvas / unknown |
| `intent` (8) | idle / type / click / scroll / wait / confirm / dismiss / navigate |
| `confidence` | 0~1 标量：`0.5 * sigmoid(conf_logit) + 0.5 * mean(max softmax prob)` |

## 2. 输入表示

- **frame**：`3 x 128 x 128` RGB，变化区（diff bbox 中心）裁剪，归一化 `(x/255 - 0.5) / 0.5`。
- **temporal**：`8 x 64 x 64` 灰度，同一裁剪区域的前 8 帧（24fps 约 333ms 历史），归一化同上。
- **ax**：48 维向量（见 `training/synth.py` 的 `AX_LAYOUT`）：
  - 组件出现 one-hot (9)、组件计数/4 (9)
  - focused、focused_is_text、文本长度/64、text_changed
  - modal_present、loading_present、scroll_offset/200、selection_present
  - cursor_in_crop、cursor_x、cursor_y（裁剪区内归一化）
  - n_nodes/32、backdrop_dim、focus_ring、anim_phase、search_len/64、menu_open、time_since_action/1000、click_count/4

## 3. 模型结构

`training/model.py` 中 `FIMModel`，共 **130,459** 参数（远小于 5M 预算）：

```
frame (3x128x128) ──► 4x Conv-BN-ReLU (3→16→32→48→64, stride 2) ──► GAP(2x2) ──► 256
temporal (8x64x64) ─► 3x Conv-BN-ReLU (8→16→32→32, stride 2) ────► GAP(2x2) ──► 128
ax (48) ────────────► MLP 48→64→64 ──────────────────────────────────────────► 64
                                    concat(448) → Linear 128 + ReLU + Dropout(0.1)
        ├─ change_head     Linear 128→9
        ├─ component_head  Linear 128→9
        ├─ intent_head     Linear 128→8
        └─ confidence_head Linear 128→1
```

- 推理输出：`predict()` 返回三个 argmax 短码、各类概率与 confidence。
- 导出：`training/export.py` 产出权重副本 `.pt`、TorchScript `.pt` 与 ONNX（`opset 17`，动态 batch），附 `export_manifest.json`。MLX 未采用（当前环境优先 PyTorch CPU/MPS，已满足 <30ms 目标）。

## 4. 合成数据（`training/synth.py`）

18 个场景模板覆盖全部 9 个 change_type、9 个 component、8 个 intent：

- 基础场景：随机背景（亮/暗）、随机干扰控件（button/item/link/canvas）。
- 动作场景：idle、wait_loading（spinner）、type_textfield/searchbox、click_button/textfield/link/item/menu、selection_link、scroll_canvas/menu/item、confirm_dialog、dismiss_dialog/menu、navigate_canvas。
- 每样本渲染 9 帧（前 8 帧为历史，最后一帧为变化后），在 256x192 全画幅上围绕目标控件裁剪 128x128，前 8 帧缩成 64x64 灰度栈。
- 可复现：样本种子 = `seed * 1_000_003 + index`，同一 seed 产出的 `content_sha256` 完全一致。
- 中文文本可选：`--chinese`，若系统存在 PingFang/STHeiti/Noto CJK 字体则渲染中文，否则回退英文。
- 产物：`images/*.png`、`seq/*.npy`、`labels.jsonl`、`manifest.json`（默认 800 train / 200 val 约 40MB、8 秒内生成）。

## 5. 真实数据来源与打标流程

### 5.1 采集（macOS 24fps）

1. **录屏**：`ScreenCaptureKit` 以 24fps 抓主屏（或活动窗口）帧，保留最近 8 帧环形缓冲；帧以 H.264 低码率或按需 PNG 落盘。
2. **帧差分与裁剪**：与 runtime 一致，对相邻帧做灰度/降采样差分，取变化 bbox 外扩 16px，中心裁剪 128x128；同时保存前 8 帧同区域 64x64 灰度栈。
3. **AX 摘要**：每帧同步抓取 `AXUIElement` 树（或每 2~3 帧一次），只保留轻量摘要：可见控件类型计数、focused 控件类型、文本框内容长度/是否变化、modal/loading/滚动偏移/选中状态、光标位置（`CGEvent`）、节点总数、距上次动作时间等，映射到同一 48 维特征。
4. **动作日志**：同步记录 `CGEvent`（鼠标点击/拖动/滚轮/键盘输入）与可选的 Agent 动作（click/type/scroll/confirm/dismiss/navigate），带时间戳，用于生成 intent 弱标签。
5. **隐私处理**：本地脱敏，文本区域可模糊或只保留 AX 长度/哈希；密码框内容一律丢弃；数据仅本地存储。

目录约定（真实数据可直接复用 `FIMDataset` 格式）：
`data/real/<session>/images/*.png`、`seq/*.npy`、`labels.jsonl`（字段同合成数据，`meta.source="real"`）。

### 5.2 打标流程（教师模型蒸馏 + 人工抽检）

1. **自动初标**：用动作日志 + 帧差分 + AX 变化规则生成 `change_type/component` 弱标签（如出现新模态框 → modal/dialog/confirm；文本框内容长度增加 → text_change/textfield/type；滚动偏移变化 → scroll/canvas/scroll）。
2. **教师模型蒸馏**：对规则难以判定的片段（焦点切换、无动作 loading、歧义 selection 等），把「变化帧 + 8 帧历史 + AX 摘要」送入云端/大参数多模态教师模型（或强本地 VLM），用固定短码 prompt 要求输出 `change_type/component/intent` 与置信度；教师结果作为软/硬标签，并记录教师版本与 prompt hash。
3. **一致性过滤**：规则标签与教师标签一致 → 高置信样本；不一致或教师低置信 → 进入人工队列。
4. **人工抽检**：按场景/类别分层随机抽检（建议每类 ≥30 条/周），双人复核分歧样本；统计抽检一致率，低于阈值（如 <95%）时回退重标或调整规则。人工确认的样本可回流为金标验证集。
5. **划分**：按录制 session 划分 train/val/test，避免同一界面泄漏；保持类别均衡与长尾真实分布两套评估。

## 6. 训练

```bash
cd training
uv sync                      # 或直接使用已建好的 .venv（torch 2.15 + numpy + pillow + onnx + pytest）
uv run python synth.py --out data/synth --n-train 800 --n-val 200 --seed 42
uv run python train.py --data-dir data/synth --epochs 5 --batch-size 64 --lr 4e-3 \
    --device auto --out checkpoints/fim.pt --metrics metrics.json
uv run python eval.py --checkpoint checkpoints/fim.pt --data-dir data/synth \
    --split val --report outputs/eval_report.json
uv run python export.py --checkpoint checkpoints/fim.pt --out-dir outputs/export
uv run pytest
```

### 默认超参

| 项 | 值 |
| --- | --- |
| 优化器 | AdamW, lr 4e-3, weight_decay 1e-4, CosineAnnealingLR |
| batch size | 64 |
| epochs | 5（默认 CLI 4） |
| 损失 | `1.0*CE(change) + 1.0*CE(component) + 1.5*CE(intent) + 0.2*BCE(conf, 三头全对)` |
| 设备 | auto（MPS 可用则 MPS，否则 CPU）；`--device cpu/mps` 可强制 |
| 指标 | change/component/intent accuracy、macro-F1、joint acc、confidence mean、ECE |
| 复现 | `--seed 0`（torch/numpy），数据 `--data-seed 42` |

### 实测（Apple Silicon 8GB, macOS, Python 3.14, torch 2.15, MPS）

合成数据 800 train / 200 val（seed 42），5 epochs，总耗时约 40s（首次 MPS 编译 epoch 约 15s，之后 3~9s/epoch）：

| 任务 | accuracy | macro-F1 |
| --- | --- | --- |
| change_type | 0.895 | 0.820 |
| component | 0.860 | 0.787 |
| intent | 0.885 | 0.790 |

- joint acc 0.765，confidence mean 0.775，ECE 0.082；checkpoint 530KB，ONNX 515KB。
- 模型参数量 130,459；CPU 单帧推理（batch=1）中位 **1.36ms**，P95 **3.68ms**，进程峰值 RSS **196MB**。

## 7. 延迟 / 内存目标

| 指标 | 目标 | 当前实测（M 系列 CPU） |
| --- | --- | --- |
| 单帧推理延迟 | < 30ms/帧 | 中位 1.4ms，P95 3.7ms |
| 模型内存 | < 2GB | 进程峰值 RSS 196MB（含 PyTorch） |
| 参数量 | < 5M | 0.13M |
| 权重体积 | — | 530KB（TorchScript 586KB / ONNX 515KB） |

运行时建议：模型常驻内存，帧差分与裁剪在采集线程完成，推理线程以 batch=1 消费；每帧只做一次前向，避免重复预处理。真实数据训练后需重新测 P95 延迟与校准误差（ECE），若 confidence 偏差大，可用验证集做温度缩放。
