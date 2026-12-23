# SkyFree FIM Predictor 1.0 · 阶段一技术审计报告

- 审计日期：2026-12-23
- 审计范围：仅阶段一（了解项目），未修改任何现有代码、未训练、未删除文件
- 审计对象：`/Users/zzy/Desktop/code/thunder-agent`
  - Git 分支：`main`
  - 远端：`https://github.com/zzy35150310/SkyFree.git`
  - 最新提交：`e8ddb9e`（2026-12-20 18:16:12 +0800，`fix(signing): ...`）
  - 注意：`/Users/zzy/Desktop/源码-给GPT/SkyFree` 是 2026-12-23 导出的源码快照（不含 `.git`、`.venv`、`data/`、`checkpoints/`、`outputs/`），不是正在开发的仓库。
- 本报告所有数字均来自本机可复现命令，见文末「证据与复现」。

---

## 一、已经实现的功能

### 1. FIM v2 模型结构（`training/model.py`）

- `FIMModel` 参数量实测 **609,747**（`count_parameters`），与任务书一致。
- 输入：
  - `frame`：`(B, 3, 128, 128)` RGB 归一化裁剪图；
  - `temporal`：`(B, 8, 64, 64)` 灰度历史帧，归一化；
  - `ax`：`(B, 48)` AX 摘要特征（`synth.AX_LAYOUT`）。
- 结构：残差块 + SE 通道注意力；frame 编码器吃 `frame` 与 `frame - upsample(temporal[-1])` 的 6 通道运动差分；temporal 编码器吃 8 帧 + 首尾差的 9 通道；AX 走 48→96→96 MLP；拼接后 Linear 224 + LayerNorm + ReLU + Dropout(0.15) → 192，再分四个头。
- 输出：`change_type`（9 类：none/appear/disappear/text_change/focus/modal/loading/scroll/selection）、`component`（9 类）、`intent`（8 类：idle/type/click/scroll/wait/confirm/dismiss/navigate）、`confidence_logit`（1 维）。
- `predict()` 的 `confidence = 0.5 * sigmoid(confidence_logit) + 0.5 * 三个头 max softmax 的均值`。
- checkpoint 保存/加载接口：`save_checkpoint` / `load_checkpoint`，meta 中记录 `arch="fim_v2_res_se_motion"`。

### 2. 合成数据生成器与标签体系（`training/synth.py`）

- 18 个场景模板：`idle_unknown / idle_canvas / wait_loading / type_textfield / type_searchbox / click_button / click_textfield / click_link / click_item / click_menu / selection_link / scroll_canvas / scroll_menu / scroll_item / confirm_dialog / dismiss_dialog / dismiss_menu / navigate_canvas`。
- 每个样本生成：`128×128` 当前裁剪图、`8×64×64` 灰度历史帧、48 维 AX 特征、3 个分类标签（`labels` 与 `labels_idx`）。
- 支持真实截图背景合成：`real_bg_dir` + `real_ratio` + `max_bg`，把合成控件画在真实桌面截图裁片上；`meta.bg` 标记 `"real"` 或 `"synth"`。
- `generate_dataset` 输出：`images/*.png`、`seq/*.npy`、`labels.jsonl`、`manifest.json`（含 seed、n_train/n_val、real_bg_dir、real_ratio、real_count、content_sha256）。
- 现有数据集实测（`training/data/`，共 359MB）：

| 数据集 | train | val | real_ratio | real_count | seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `mix_en` | 3000 | 500 | 0.45 | 1568 | 501 |
| `mix_zh` | 2400 | 500 | 0.45 | 1303 | 502 |
| `hard_val` | 0 | 500 | 1.00 | 500 | 777 |
| `val_synth` | 0 | 400 | 0.0 | 0 | 42 |
| `synth` | 800 | 200 | 未设置 | 未设置 | 42 |

- 所有标签均由场景模板确定性生成，属于 **synthetic / weak 标签**，不是真实人工标注；当前 `labels.jsonl` 字段只有 `id / split / frame / temporal / ax / labels / labels_idx / meta`，**没有** `label_source`、`annotator_confidence`、`session_id` 等来源/可信度字段。

### 3. 训练脚本（`training/train.py`）

- 支持 `--data-dir` 逗号多目录；有 `.venv`、固定随机种子（torch/numpy）、AdamW + CosineAnnealingLR、`label_smoothing=0.05`、EMA（`--ema-decay 0.995`）、数据增强（`--augment`）、验证集评估、按三类 acc 均值保存最佳 checkpoint 与 `metrics.json`。
- 实测 `training/metrics.json`：18 epochs，MPS，耗时 **1827.67s**，best epoch 18，参数量 609,747；记录 best val 指标和逐 epoch history。
- 注意：没有断点续训参数，没有早停参数，checkpoint 只保存 EMA 最佳权重；未在 `metrics.json` 中记录 Python/torch/依赖版本。

### 4. 评测脚本与现有报告（`training/eval.py`、`training/outputs/`）

- 支持 accuracy、Macro-F1（三类任务）、`joint_acc`、`confidence_mean`、ECE（10 bins）、混淆矩阵；输出 JSON 报告。
- 现有报告：
  - `training/outputs/eval_report.json`：1000 样本（`mix_en,data/mix_zh`），三类 acc 均为 1.000，ECE 0.0219；
  - `training/outputs/eval_report_hard.json`：500 样本（`hard_val`），change 1.000 / component 0.998 / intent 1.000 / joint 0.998 / ECE 0.0197。
- 这些成绩是**合成数据成绩**：`hard_val` 的背景来自真实截图裁片，但前景控件和标签仍是合成模板生成的，不是真实录屏真值标注。

### 5. 导出与推理（`training/export.py`、`training/infer.py`、`training/bench.py`）

- `export.py` 导出 `fim_weights.pt`、`fim_torchscript.pt`、`fim.onnx` 与 `export_manifest.json`；实测产物在 `training/outputs/export/`：`fim.onnx` 2,460,165 字节（约 2.46MB），`fim_torchscript.pt` 2,607,235 字节，`fim_weights.pt` 2,488,671 字节。
- `training/infer.py` 提供 `FIMInferencer`（checkpoint 或 ONNX）和 `FIMStub` 离线兜底；支持单图 + 可选 temporal/ax 推理，返回三类标签与置信度。
- `training/bench.py` 输出 CPU FP32 / TorchScript CPU / Torch INT8 / MPS FP16 / ONNX 的 median、mean、P95。现有 `outputs/benchmark.json` 实测：ONNX CPU median **1.569ms**、P95 2.624ms（onnxruntime 1.32.0）；TorchScript CPU median 2.16ms、P95 5.499ms。任务书中的「约 1.57ms/帧」有本地证据支持。

### 6. 运行时接入（`runtime/fim_ondemand.py`、`services/agent/general_runner.py`）

- `OnDemandFIM` 按需运行：无后台线程；先把截图缩成 160px 宽灰度做变化检测；变化像素占比低于阈值时完全不调模型；只有变化时才裁 128×128 小片，拼 8 张历史缩略图调用 `training.infer.load_fim(..., kind="checkpoint")`；模型懒加载，加载失败降级不崩。
- `OnDemandVideoAdapter` 被 `general_runner.py` 默认使用（`--no-fim` 可关，`--fim-checkpoint` 可指定权重，`--video-stream` 可回退旧的常驻流）。
- 现有测试 `services/agent/tests/test_fim_ondemand.py` 覆盖无变化不推理、变化才推理、懒加载等行为。

### 7. 真实屏幕采集/回放骨架（`training/collect.py`、`training/realscreen.py`、`runtime/video_stream.py`）

- `collect.py` 通过 `thunder-agentd` 的 `capture` 协议抓屏，支持 `--fps`、`--duration`、`--frames`、`--display`、`--format png/jpeg`、`--dry-run`，写 `labels_pending.jsonl`，每条有 `timestamp`。
- `realscreen.py` 实现「抓两帧 → 帧差分 → 变化区裁剪 → FIM 推理」的演示流水线。
- `runtime/video_stream.py` 有连续采样/帧差分/摘要逻辑（旧的 2fps 视频流路径保留）。
- 现有测试：`training/tests` 35 项全部通过；`evals/tests` 23 项全部通过（`pytest` 实测）。

---

## 二、只有文档描述、没有代码实现的功能

以下按任务书阶段列出，当前仓库中**没有**对应实现：

1. **阶段二：完整的数据采集与数据集设计**
   - 没有 macOS 连续屏幕录制并 5 FPS 切片成训练样本的完整流水线（`collect.py` 只是原始抓帧骨架，抓完写 `labels_pending.jsonl`，不做切片/配对/清洗）。
   - 没有正式的「数据集目录结构 + JSON Schema + 采集流程 + 标注规范」文件。
   - 没有历史帧与未来帧自动配对（现有 FIM 输入 8 帧历史、标签是当前帧意图，不是未来帧配对）。
   - 没有记录 UI 状态/窗口变化/界面事件的结构化采集字段（当前只有屏幕帧与时间戳，AX 特征仅在运行时近似映射）。
   - 没有人工修正标签工具、没有自动去重、没有数据质量检查、没有 Session 级 train/val/test 隔离。
   - 没有匿名化与敏感窗口排除机制。
   - 没有原始数据与处理后数据的对应关系清单。

2. **阶段三：自动标注工具**
   - 没有针对真实录屏自动生成基础 UI 变化标签的代码；`labels_pending.jsonl` 没有自动回填标签。
   - 没有重复样本检测、无效帧过滤、Session 划分、数据集统计报告、数据可视化检查工具。
   - 没有 `label_source`（synthetic / weak_label / human）/ 标注可信度字段。

3. **阶段四：FIM Predictor 1.0**
   - 没有「根据过去 8 帧预测未来 1 秒界面变化」的模型；现有 FIM v2 本质上是对**当前帧**做 change/component/intent 三分类，不是未来状态预测。
   - 没有 Future State Prediction Head、Event Classification Head（未来事件）、Time Prediction Head、置信度/不确定性标记。
   - 没有可选时间间隔输入，也没有未来 UI 状态特征/结构化 UI 状态输出。
   - 没有方案 A（直接预测未来视觉特征）与方案 B（预测结构化 UI 状态与事件）的对比与参数量估算。

4. **阶段五：训练与优化中缺失的部分**
   - 无断点续训、无 Early Stopping、无 `Persistence Baseline`。
   - 无「真实数据 / 合成数据 / 弱标注数据」的来源区分与分别统计。
   - 无状态预测准确率、事件预测准确率、时间预测误差的指标（当前只有 change/component/intent 分类指标）。
   - 无依赖版本记录（Python/torch/onnxruntime 等）。
   - 无「先小规模跑通再扩大」的可配置真实数据训练流程（现有数据全部是合成/真实背景合成）。

5. **阶段六：真实世界测试**
   - `evals/` 中没有 FIM 相关评测（实测 `grep -ril fim evals` 无结果）。
   - 没有独立录制的真实桌面测试 Session、真实人工标签、按应用/类别统计、误报率、持续运行资源占用、预测提前量、Persistence Baseline 对比。
   - 现有的 `eval_report*.json` / `benchmark.json` 都不是 Predictor 1.0 的真实世界 benchmark，也没有 benchmark.md、错误样本报告、按类别混淆矩阵输出。

6. **阶段七：接入 SkyFree 作为 Predictor**
   - 当前接入的是「当前帧意图模型」，没有未来预测结果、预测与真实差异记录、Predictor 独立开关、ONNX Runtime 运行时路径（`runtime/fim_ondemand.py` 只调用 `kind="checkpoint"`）、Shadow Mode（只观察预测不控制鼠标键盘）等 Predictor 专属集成。
   - 没有「预测结果不得绕过安全审核直接执行高风险操作」的 Predictor 专项接口约束（现有安全审核属于 Agent 动作层，但尚未与未来预测对接）。

7. **最终审查**
   - 尚无针对 Predictor 1.0 的数据泄漏、ONNX/PyTorch 一致性、长时间内存/性能退化、错误预测影响等专项审查报告。

---

## 三、存在的问题（按影响排序）

1. **v2 代码与指标尚未进入 Git，GitHub 上拿不到当前成果**
   - `git status --short` 显示：11 个已跟踪文件被修改（`README.md`、`docs/fim.md`、`docs/video-stream.md`、`pyproject.toml`、`services/agent/general_runner.py`、`training/eval.py`、`training/metrics.json`、`training/model.py`、`training/synth.py`、`training/train.py`、`uv.lock`）；另有 3 个未跟踪的已有文件（`runtime/fim_ondemand.py`、`services/agent/tests/test_fim_ondemand.py`、`training/tests/test_synth_real.py`，均为 v2 按需推理/真实背景测试代码），以及本报告文件。
   - `training/checkpoints/`、`training/outputs/`、`training/data/` 被 `.gitignore` 忽略，`git ls-files` 统计为 **0** 个文件。`training/checkpoints/fim.pt` 只在本地，仓库没有权重。
   - 最新提交 `e8ddb9e` 停在 2026-12-20 18:16；当前 v2 改动、checkpoint、ONNX、数据集都无法从 GitHub 复现。

2. **现有高分不能当作真实世界准确率，且存在背景泄漏风险**
   - `hard_val` 的 500 个样本全部来自 `real_bg_dir=/Users/zzy/Desktop/code/thunder-agent/logs/general/screenshots`（138 张截图）；`mix_en`、`mix_zh` 也使用同一个目录、同一批截图作为背景池。train/val/hard_val 之间共享真实背景，不是 Session 级隔离。
   - 标签由合成场景模板生成，不是真实操作录屏的人工真值；`docs/fim.md` 也注明 hard_val 只是真实背景鲁棒性验证。95%+ 的高分应标注为合成/背景合成成绩，不能宣传为真机准确率。
   - 数据集划分按样本随机分层（同一背景、同一模板场景可能出现在训练与验证），存在数据泄漏隐患；尚未做 Session 隔离。

3. **完全没有真实人工标注数据**
   - `training/data` 下只有 `hard_val / mix_en / mix_zh / synth / val_synth` 五个合成或真实背景合成数据集；没有真实录屏的连续视频/帧数据，也没有人工标签。
   - `collect.py` 只写到 `labels_pending.jsonl`，没有后续标注、切片、配对、审核闭环。

4. **标签 schema 不满足新任务要求**
   - `labels.jsonl` 缺少 `label_source`、可信度、`session_id`、原始录制来源、人工确认状态等字段；当前无法区分 synthetic / weak_label / human，违反任务书「每条样本必须记录数据来源、标签来源、标注可信度」的前置设计。

5. **模型任务定义与 FIM Predictor 1.0 不匹配**
   - 现有模型输入历史 8 帧，但输出的是当前帧的 change_type/component/intent，属于「当前界面意图识别」；没有未来视觉状态、未来事件类别、未来变化时间、预测置信度与不确定性。直接拿它当 Predictor 会有任务错位风险。

6. **真实采集与数据路径不可移植**
   - `mix_en/manifest.json` 等记录 `real_bg_dir` 为绝对路径 `/Users/zzy/Desktop/code/thunder-agent/logs/general/screenshots`，该目录不在 Git 中；换机器无法按 manifest 复现数据集。
   - `collect.py` 依赖本地 `thunder-agentd` 二进制（本机 `native/.build/release/thunder-agentd` 存在），但真实连续录制尚未产出任何数据。

7. **双 Python 环境存在版本差异**
   - `training/.venv`：Python 3.14.7，torch 2.15.0，onnxruntime 1.32.0；主仓库 `.venv`：Python 3.12.14，torch 2.16.0。后续 Predictor 训练/导出/运行时集成需要统一或明确锁定版本，否则 checkpoint/ONNX 兼容性和复现性有风险。

8. **测试覆盖偏「存在性」而非真实世界评测**
   - 35 项 training 测试 + 23 项 evals 测试全部通过，但 `evals/` 与 FIM 完全无关；没有真实桌面 benchmark、错误样本分析、资源占用测试。

---

## 四、可以直接复用的代码

| 文件/模块 | 可复用内容 |
| --- | --- |
| `training/model.py` | `ResBlock`、`SEBlock`、`FIMModel` 编码器结构、`count_parameters`、`save_checkpoint`/`load_checkpoint`、`select_device` |
| `training/dataset.py` | `FIMDataset`、`load_records`、`class_counts`，可扩展加入 `session_id`、未来帧标签、来源字段 |
| `training/synth.py` | 18 个 UI 场景模板、`AX_LAYOUT`/`ax_to_features`、真实背景裁片合成 `load_real_backgrounds`、`generate_dataset`、`SCENARIOS` |
| `training/augment.py` | 亮度/对比度/模糊/JPEG/缩放/遮挡等数据增强 |
| `training/train.py` | 训练循环、EMA、label smoothing、评估回调、best checkpoint 保存、metrics.json 输出 |
| `training/eval.py` | `confusion_matrix`、Macro-F1、ECE、`run_eval`、`print_report` |
| `training/export.py` | `FIMExportWrapper`、TorchScript/ONNX 导出（opset 17、动态 batch）、export_manifest |
| `training/infer.py` | `FIMInferencer`（checkpoint/ONNX）、`FIMStub`、`load_fim` |
| `training/bench.py` | `bench_callable`、P95 计时、ONNX/TorchScript/MPS/INT8 多路径 benchmark |
| `training/collect.py` | daemon 抓屏协议、时间戳、`labels_pending.jsonl` 写入、dry-run 模式 |
| `training/realscreen.py` | 抓帧→差分→变化区裁剪→FIM 推理演示流水线 |
| `runtime/fim_ondemand.py` | `OnDemandFIM` 懒加载/变化检测/小片裁剪、`OnDemandVideoAdapter`、`ax_features_from_snapshot` |
| `services/agent/general_runner.py` | 按需 FIM 接入、`--no-fim`/`--fim-checkpoint` 开关 |
| `training/tests/*` | 35 项单元测试，覆盖模型、合成数据、训练、导出、推理、评测、benchmark、采集、realscreen |
| `training/data/*` | 可复用为合成/背景合成基线数据（必须明确标注 synthetic，不可当真实测试集） |

---

## 五、必须新开发的模块（对应后续阶段）

1. **数据 schema 与 Session 管理**
   - 定义并固化数据集目录结构、`JSON Schema`、`manifest.json`、样本元数据（`session_id`、`source`、`label_source`、`label_confidence`、`raw_ref`、`processed_ref`）。
   - Session 级 train/val/test 隔离与可复现划分；敏感窗口/隐私区域排除与匿名化；去重与质量检查。

2. **真实录屏采集器（macOS，5 FPS）**
   - 连续屏幕采集、帧切片、时间戳对齐、窗口/UI 事件记录、JPEG 帧压缩存储（控制磁盘占用）、历史帧与未来帧自动配对（8 帧历史 → 1 秒后未来）。
   - 建议独立于 `collect.py` 骨架开发新模块或在其上扩展，不破坏现有 `collect.py` 测试。

3. **自动/弱标注与人工修正工具**
   - 自动生成基础 UI 变化标签，强制标记 `label_source=synthetic/weak_label`；人工审核界面/CLI 修正标签并记录 `human` 来源与可信度；禁止把自动标签写成人工标签。

4. **FIM Predictor 1.0 模型**
   - 方案 A / 方案 B 对比与参数量估算；轻量视觉编码器 + GRU/TCN + 四头（未来状态、未来事件、变化时间、置信度/不确定性）；可选 Δt 与 UI 状态特征输入；保持 CPU/ONNX 友好与参数量克制。

5. **训练/评估升级**
   - 断点续训、Early Stopping、Persistence Baseline、数据来源分桶报告、真实/合成/弱标注分开统计、状态/事件/时间指标、ECE、CPU 延迟与 P95、依赖版本写入 metrics、ONNX 导出一致性测试。

6. **真实世界评测系统**
   - 独立录制的真实 Session 测试集（Finder、Safari、VS Code、系统设置、TextEdit、Dock、窗口开关、滚动、加载、弹窗、遮挡、未知组件等）；按应用/类别统计、误报率、提前量、持续运行资源占用；输出 `benchmark.json`、`benchmark.md`、错误样本报告、混淆矩阵、性能报告。

7. **SkyFree 集成（Shadow Mode）**
   - 统一预测接口、保留 FIM v2 独立运行、Predictor 可开关、ONNX Runtime 推理、加载失败回退、预测与真实差异日志、安全审核前置；只观察预测、不控制鼠标键盘。

---

## 六、证据与复现命令

```bash
cd /Users/zzy/Desktop/code/thunder-agent

# 代码/数据现状
git status --short
git log -1 --format='%h %ad %s' --date=iso
git ls-files training/checkpoints training/outputs training/data | wc -l   # 0

# 模型参数量
training/.venv/bin/python -c "import sys; sys.path.insert(0,'training'); from model import FIMModel,count_parameters; print(count_parameters(FIMModel()))"
# -> 609747

# 测试
training/.venv/bin/python -m pytest training/tests -q -p no:warnings   # 35 passed
.venv/bin/python -m pytest evals/tests -q -p no:warnings              # 23 passed
grep -ril fim evals | wc -l                                           # 0

# 数据集 manifest
python3 - <<'PY'
import json
for d in ['mix_en','mix_zh','hard_val','val_synth','synth']:
    m=json.load(open(f'training/data/{d}/manifest.json'))
    print(d, m.get('n_train'), m.get('n_val'), m.get('real_ratio'), m.get('real_count'), m.get('real_bg_dir'))
PY

# 现有报告
cat training/outputs/export/export_manifest.json
cat training/outputs/benchmark.json
cat training/outputs/eval_report_hard.json
```

---

## 七、阶段一结论与待确认事项

- **结论**：SkyFree 已有可用的 FIM v2「当前帧意图识别」模型与合成数据/训练/导出/评测/按需推理链路；但它不是任务书要求的「未来界面变化预测器」。当前最大缺口是：
  1. 没有真实连续桌面录制与 Session 级数据集/人工标注体系；
  2. 没有未来帧配对与 FIM Predictor 1.0 模型/训练/真实世界 benchmark；
  3. 现有 eval 分数来自合成与真实背景合成数据，不能作为真实世界准确率；
  4. v2 代码、权重、数据均未进入 Git，GitHub 当前无法复现。
- **下一步（等确认后再做）**：进入阶段二，先输出「数据集目录结构、JSON Schema、采集流程、标注规范」设计文档，不写采集代码，等确认后再进入阶段三实现采集与自动标注工具。
- **本轮未做**：没有修改任何已有文件、没有运行训练、没有安装依赖、没有删除/覆盖数据；仅新增本报告文件。