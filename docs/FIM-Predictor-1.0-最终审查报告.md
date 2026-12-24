# FIM Predictor 1.0 · 最终审查报告

- 审查日期：2026-12-24
- 审查对象：`/Users/zzy/Desktop/code/thunder-agent` 中 FIM Predictor 1.0（阶段一至阶段七）
- 审查依据：`/Users/zzy/Desktop/SkyFree-FIM-豆包任务书.md` 的“最终审查”清单
- 审查方式：独立只读代码审查 + 可复现自动审计脚本；**未修改任何现有训练/运行时代码、标签、数据划分或 checkpoint**
- 数据来源声明：本报告中的数据集审计和模型对比主要基于 `training/data/predictor_mix_en`（全部 `source=synthetic, label_source=synthetic`）。**所有 synthetic 指标只用于暴露实现缺陷，不是真实世界准确率。**

## 结论

**不建议将当前 v1 checkpoint/ONNX 作为“真实世界未来界面预测”发布；保持影子模式（Shadow Mode）且不要让其预测文本影响 Agent 决策。**

审查发现一个会直接推翻阶段五/阶段七成绩的阻断问题：**训练输入 `ui_state` 来自变化发生后的 AX 状态（`after_ax`），其中多个特征是未来标签的直接代理**。运行时和阶段六评测实际传入全零 `ui_state`，导致真实运行时分布下验证集 joint accuracy 从 `0.968` 跌到 `0.190`，ECE 从 `0.0356` 升到 `0.6476`，但平均置信度仍有 `0.838`。此外，synthetic 历史帧 100% 是 8 帧完全相同的静态图，影子对比记录还存在确认的内存无上限增长。

---

## 可复现命令与产物

```bash
cd /Users/zzy/Desktop/code/thunder-agent
training/.venv/bin/python training/predictor/final_audit.py \
  --out-dir training/outputs/predictor/v1_final_audit \
  --shadow-observations 3000 --inference-iters 5000

cd training && .venv/bin/python -m pytest tests/test_predictor_final_audit.py -q
```

- 审计脚本：`training/predictor/final_audit.py`
- 审计测试：`training/tests/test_predictor_final_audit.py`（6 项通过）
- 审计 JSON：`training/outputs/predictor/v1_final_audit/final_audit.json`（ignored 产物）
- 自动摘要：`training/outputs/predictor/v1_final_audit/final_audit.md`（ignored 产物）
- 本次审计使用正式产物：`training/outputs/predictor/v1_phase5_en/fim_predictor_v1_best.pt`、`fim_predictor_v1.onnx`

---

## P0 阻断问题

### P0-1 标签泄漏：训练输入包含未来 AX 状态，运行时却传全零

**证据链（代码位置）**

1. `training/synth.py:826-834`：
   - `history = frames[:SEQ_LEN]` 取变化前的 8 帧；
   - `current = frames[-1]` 取变化后的未来帧；
   - `ax_vec = ax_to_features(raw["after_ax"])`，即 **`ax` 来自变化后的状态**。
   - 各场景把 `text_changed=True`、`modal_present=True`、`loading_present=True`、`selection_present=True` 等只写在 `after_ax` 上（例如 `synth.py:528-529`、`552-558`、`575-579`、`609-612` 等）。
2. `training/predictor/synth_future.py:141` 把 `s["ax"]` 写入每条记录的 `"ax"` 字段。
3. `training/predictor/dataset_v1.py:136-172` 直接读取 `rec["ax"]` 作为 `ui_state` 输入模型。
4. `runtime/fim_predictor_v1.py:635` 在 `ui_state is None` 时使用全零；`runtime/fim_ondemand.py:397` 调用 `self.predictor.observe(image)` 时没有传 `ui_state`；`training/predictor/benchmark_v1.py:131` 也固定 `ui_state = zeros`。

**直接对应关系（`predictor_mix_en` 4100 条记录）**

| AX 输入特征 | 规则准确率 | 说明 |
|---|---:|---|
| `text_changed` | 1.000000 | `ax[21]==1` 当且仅当 `change_type == text_change` |
| `modal_present` | 1.000000 | `ax[22]==1` 当且仅当 `change_type == modal` |
| `loading_present` | 1.000000 | `ax[23]==1` 当且仅当 `change_type == loading` |
| `selection_present` | 1.000000 | `ax[25]==1` 当且仅当 `change_type == selection` |

**验证集指标对比（500 条 synthetic val，同一 checkpoint）**

| 指标 | 训练分布（传入泄露的 future AX） | 运行时真实分布（全零 AX） |
|---|---:|---:|
| `joint_acc` | **0.968** | **0.190** |
| `change_type_acc` | 0.998 | 0.198 |
| `change_type_macro_f1` | 0.998342 | 0.094436 |
| `component_acc` | 0.972 | 0.420 |
| `component_macro_f1` | 0.969285 | 0.260972 |
| `intent_acc` | 0.996 | 0.196 |
| `intent_macro_f1` | 0.995131 | 0.107931 |
| `state_mse` | 0.010496 | 0.041691 |
| `val_loss` | 0.139665 | 13.911475 |
| `ece_change_type` | 0.041392 | 0.583658 |
| `ece_joint_confidence` | 0.035624 | **0.647563** |
| `mean_confidence` | 0.950504 | **0.837563** |
| `uncertainty_flag_rate` | 0.0 | **0.0** |

**结论**

- 阶段五报告里的 `joint_acc=0.968`、`change Macro-F1=0.998` 等成绩**不能代表运行时模型能力**，因为训练时模型可以通过泄漏的未来 AX 特征直接读出答案。
- 运行时/阶段六评测固定传入全零 AX，训练与推理输入分布严重不一致；阶段五的 synthetic 指标、阶段七冒烟指标都受此影响。
- 阶段六在真实单样本上的高置信度误报（`confidence=0.959471`、`ECE_joint=0.959471`）与这一泄漏/分布错配一致。

**修复建议（本轮审查未实施）**

- 训练输入禁止使用 `after_ax`；如要使用 UI 特征，只能从**预测时刻之前已可获得的 AX 快照**计算（`before_ax`），并生成与线上 `ax_features_from_snapshot` 一致的离线特征。
- 最直接的安全修复是训练时 `ui_state` 全零或只使用 pre-state 特征，与运行时输入严格对齐；修改后必须重新生成数据/重训/重评，旧 checkpoint 不应继续作为发布模型。
- 在训练日志与指标中增加“与运行时相同的特征构造”校验，禁止使用 `rec["ax"]` 这种未来字段直读。

### P0-2 合成“时序”数据实际上是静态单帧，且 train/val 存在重复/背景共享

**证据**

1. **历史帧 100% 静态**：`predictor_mix_en` 与 `predictor_mix_zh` 中 `all_8_history_frames_identical_ratio` 的 train/val 都是 `1.0`（100% 样本的 8 帧历史完全相同）。
   - 原因：`training/synth.py:462-493` 的 `finish()` 对大多数场景循环渲染 `before` 场景 8 次，最后才 append `after` 帧；输入历史没有任何运动/过渡。
   - 因此模型学到的是“静态图 + 未来 AX 泄漏”的分类，而不是真实的“连续历史 → 未来界面变化”时序预测；运行时送入的却是连续变化帧。
2. **Session 隔离只是形式**：`synth_future.py:134` 给每条样本分配独立 `session_id`（`synth_901_000000` 等），所以 `session_overlap_train_val=[]` 不能证明场景/背景隔离；`_split_indices()`（`synth_future.py:55-104`）是按 scenario 随机切样本，不是按录制 Session 或背景场景隔离。
3. **重复样本**：
   - `predictor_mix_en`：train/val 历史数组精确 hash 重叠 **1** 条；未来帧 dHash 精确重复 **36 / 500**，Hamming≤4 近重复 **213 / 500**。
   - `predictor_mix_zh`：历史 hash 重叠 **1** 条；未来帧 dHash 精确重复 **41 / 500**，Hamming≤4 近重复 **204 / 500**。
4. **背景共享**：`predictor_mix_en` manifest 显示 `real_count=1881 / 4100`（`real_ratio=0.45`），合成器从 `logs/general/screenshots` 最多取 80 张真实截图作为共享背景池（`synth_future.py:106-120`），train 与 val 复用同一池且记录里没有 `background_id`，无法做背景级隔离审计。

**修复建议**

- 合成器生成真正的多帧历史（例如变化前多个不同时间点、光标移动/滚动过程），并对 train/val 按 `background_id`/场景模板/录制 Session 隔离；记录背景 ID。
- 生成后运行 dHash/精确 hash 去重，禁止跨 split 重复样本；当前 `exact_history_hash_overlap` 和未来帧近重复说明去重未落实。
- 重新生成后重新训练；在此之前不要把 synthetic 指标当成时序预测能力。

### P0-3 置信度/不确定性严重失真，OOD 输入也高置信度误报

**证据**

1. 运行时真实分布（全零 AX）验证集：`joint_acc=0.190`，但 `mean_confidence=0.838`、`ECE_joint=0.648`、`uncertainty_flag_rate=0.0`。
2. 真实弱标注样本 `phase3-real-01-000010`（真值 `none/unknown/idle`，`label_source=weak_label`）：
   - 预测 `disappear/dialog/dismiss`，`time_to_change=0.69063`，`confidence=0.959471`，`uncertainty_score=0.12844`，`uncertainty_flag=false`。
   - 运行时摘要被格式化为：`预测1s后：change=disappear component=dialog intent=dismiss 约0.69s conf=0.96 unc=0.13 backend=onnx（影子模式，仅参考，不执行动作）`。
3. 同一模型在明显 OOD 输入上也几乎相同：
   - 重复真实帧：`disappear/dialog/dismiss`，`confidence=0.960733`，`uncertainty_flag=false`；
   - 320×200 随机噪声：`disappear/dialog/dismiss`，`confidence=0.961335`，`uncertainty_flag=false`；
   - 纯灰空白图：`disappear/dialog/dismiss`，`confidence=0.972406`，`uncertainty_flag=false`。
4. 不确定性阈值 `0.55` 在本模型输出分布下从未触发；`uncertainty_score` 在验证集平均只有 `0.1327`（泄露输入）/`0.2556`（零输入）。

**结论**：当前 `confidence` 不是经过真实数据校准的概率；`uncertainty_flag` 在 synthetic 验证、真实样本、噪声、空白图上全部为 `false`，不能用于“不知道就不说”的保护。

**修复建议**

- 先用独立真实数据（含 OOD/静止/空白/噪声）做置信度校准（温度缩放/分位数阈值/显式 OOD 检测）；在未校准前不要展示高置信度给规划器。
- 对“历史帧无变化”“输入接近空白/噪声”“AX 缺失/全零”强制设置 `uncertainty_flag=true` 或直接不输出预测。
- 重新定义/下调阈值，并报告真实 OOD 上的 flag 覆盖率与误报率。

### P0-4 时间预测头没有学到可辨识的时间信号

- 验证集变化样本的 `time_to_change` 是独立随机均匀分布（0.2~1.0），模型在零 AX 下预测均值 `0.810`、标准差仅 `0.046`，`time_mae=0.2677`，比固定输出 `0.6` 的 `MAE≈0.2528` 还差。
- 说明时间头在当前数据上主要拟合均值，不能支撑“预测何时变化”的产品承诺；不应把 `约0.69s` 当成可靠提前量。

---

## P1 重要问题

### P1-1 影子对比记录内存无上限（确认泄漏）

**代码位置**：`runtime/fim_predictor_v1.py:214-216` 每次结算执行 `self.records.append(rec)`，同时 `_append_log(rec)` 追加 JSONL；`records` 是普通 list，没有容量上限或裁剪；`close()` 也没有清空 `tracker.records`。

**实测（`training/outputs/predictor/v1_final_audit/final_audit.json`）**

| 项目 | 实测值 |
|---|---:|
| 观测次数 | 3000 |
| 保留 `records` 条数 | 3008 |
| `tracemalloc` 常驻 | 8.596 MB |
| 单条 record 常驻 | ≈2857.6 字节 |
| JSONL 日志体积 | 4.657 MB（≈1548.3 字节/条） |
| `observe` 延迟 first500 p50/p95 | 2.328 / 2.957 ms |
| `observe` 延迟 last500 p50/p95 | 2.338 / 2.835 ms |

线性外推（按实测单条字节数）：

| 频率 | 1 小时常驻内存 | 24 小时常驻内存 | 24 小时 JSONL |
|---|---:|---:|---:|
| 2 fps | 20.57 MB | **493.79 MB** | 267.55 MB |
| 5 fps | 51.44 MB | **1234.47 MB** | 668.88 MB |
| 30 fps | 308.62 MB | 7406.80 MB | 4013.30 MB |

**修复建议**：`records` 改为有界 `deque(maxlen=N)` 或只保留聚合计数；`summary()` 直接从计数器计算；日志增加滚动/体积上限；`close()` 清空 records；增加长时间运行内存回归测试。

### P1-2 ONNX 与 PyTorch 一致性：通过（无阻断）

**实测（500 条 synthetic val，`use_ui=False` 运行时同分布输入）**

- 7 个原始输出最大绝对差：`3.8e-06`（`change_type_logits` 最大 `3.636e-06`，`component_logits` `3.8e-06`，`intent_logits` `3.576e-06`，其余更小）。
- 运行时解码后最大差：`future_state 5.36e-07`、`confidence 3.44e-07`、`uncertainty_score 3.66e-07`、`time_to_change 2.98e-07`、`time_sigma 1.34e-07`。
- 解码一致率：change `500/500`、component `500/500`、intent `500/500`、uncertainty_flag `500/500`。

结论：**ONNX 导出与 PyTorch 推理数值一致**，不是当前可靠性问题；不要因为其他问题误判为后端差异。

### P1-3 正确预测的语义风险：预测摘要会进入规划器上下文

**代码位置**

- `runtime/fim_ondemand.py:397,407,440` 把 `format_future_prediction(future)` 拼到 `video.summary`。
- `services/agent/real_loop.py:594-600` 把 `(observation.video or {}).get("summary")` 作为 `video_summary` 交给规划器；`services/agent/subagents.py:250-263` 放入 `video_timeline` prompt。

**结构安全仍成立**

- `FIMRuntime` 强制 `shadow_mode=True`、`authority="observe_only"`、`may_execute=False`、`requires_policy_review=True`；
- `sanitize_future_for_prompt` 递归剥离 `actions/execute/click/...` 等动作键；`predictor_may_execute()` 固定 `False`；`predictor_suggested_actions()` 固定 `[]`；现有 9 项阶段七测试全部通过。

**剩余风险**

- 虽然预测不能直接执行动作，但错误且高置信度的文本（例如真实静态画面被描述为 `disappear dialog dismiss conf=0.96`）会作为 `video_summary` 进入 LLM 规划上下文，可能诱导规划器误判“界面即将消失/弹窗将关闭”。在 P0-3 置信度未校准前，建议不要将 v1 预测文本拼入规划器摘要，或强制标注“未校准/不可信，仅日志记录”。

### P1-4 纯 ONNX 推理长时间运行观测：本窗口未见持续内存增长

**实测（5000 次固定输入 ONNX CPU 单线程）**

- RSS：`165.70 → 137.06 MB`（delta `-28.64 MB`；macOS 页回收/压缩导致非单调，不能据此断言无原生泄漏）。
- Python `tracemalloc`：增量 `177.9 KB`。
- 延迟：first500 p50/p95 `0.731 / 0.8594 ms`；last500 `0.7906 / 1.1026 ms`（约 8%~28% 上浮，可能受系统负载影响）。
- 结合 P1-1：**已确认的内存增长来自 `ShadowComparisonTracker.records`（Python 层）**；推理本身在 5000 次短窗口内没有确认泄漏，但需要更长时间（≥小时级）在真实 `general_runner` 循环中复测。

---

## 真实世界证据现状（阶段六遗留）

- `training/outputs/predictor/v1_phase6_real_eval_v2/benchmark.json`：`status="insufficient_real_samples"`，`n_samples_evaluated=1`，`label_sources=["weak_label"]`，`human=0`，`MIN_RELIABLE_SAMPLES=20`。
- 唯一真实样本 `phase3-real-01-000010` 在 `labels.jsonl` 中 `split="train"`，不是独立 held-out test；只用于跑通评测流程，不能作为独立真实测试成绩。
- 阶段六本机 daemon 截屏失败：`capture_failed: No shareable display is available`；8 类真实场景（Finder/Safari/VS Code/系统设置/窗口开关/滚动/加载/弹窗/遮挡/未知组件）未采集。
- 旧 proto 遗留：`services/mobile/server.py` health 仍指向旧 proto checkpoint/metrics；`docs/fim-predictor-runtime.md` 仍描述旧 proto（本轮未改，记录为后续清理项）。

---

## 最终放行建议

1. **当前状态：NO-GO（不能删掉“影子/未验证”声明，不能作为真实预测能力宣传）**；保留 `runtime/fim_predictor_v1.py` 的 `may_execute=False` 安全边界，但建议暂时把预测文本从 planner 的 `video_summary` 中移除，只写影子日志。
2. **重新训练前必须修复 P0-1/P0-2**：移除未来 AX 泄漏、让历史帧具有真实时序、按背景/Session 隔离并去重；修复后重新跑阶段五指标与阶段六真实评测。
3. **校准 P0-3/P0-4**：真实数据校准置信度、增加 OOD/静止检测、重新评估时间头（或明确不做时间承诺）。
4. **修复 P1-1**：影子记录改为有界/聚合，增加长跑内存测试。
5. 采集至少 20 条独立真实 Session、人工标注优先；只有真实评测通过后，才考虑从 Shadow Mode 升级。

---

## 附：本次新增文件（未改动现有实现/标签/数据）

- `training/predictor/final_audit.py`：只读可复现审计脚本。
- `training/tests/test_predictor_final_audit.py`：6 项审计脚本测试。
- `docs/FIM-Predictor-1.0-最终审查报告.md`：本报告。

> 所有 synthetic 数字仅代表合成数据上的实现诊断；真实世界准确率仍为**未验证**。