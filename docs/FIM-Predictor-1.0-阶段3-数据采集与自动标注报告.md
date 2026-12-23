# FIM Predictor 1.0 · 阶段三交付报告：数据采集与自动标注工具

日期：2026-12-24
状态：阶段三工具链已实现并通过测试，**等待用户确认后再进入阶段四**。
边界：本阶段只产出真实桌面采集与 `weak_label` 自动弱标注工具链，不修改 FIM v2 训练流程，不声称任何真实准确率。

## 1. 本阶段交付内容

| 任务书要求 | 实现文件 | 说明 |
|---|---|---|
| 连续帧切片 | `training/predictor/session_recorder.py` | 通过真实 daemon `capture` 按 5 FPS 采集整屏 JPEG（quality 0.85），也支持 `--dry-run` 生成确定性流程测试帧；写入 `session.json` / `frames.jsonl` / `events.jsonl` / `frames/*.jpg` |
| 历史/未来配对 + 时间戳对齐 | `training/predictor/build_dataset.py` | 以 `t` 为基准，最近邻匹配历史 8 帧（`t-1.4s..t`，间隔 0.2s）与未来 `t+1.0s`，容差 `0.30s`；超过容差记入 `skipped` |
| 自动基础 UI 标签 | `training/predictor/build_dataset.py` | 当前帧 vs 未来帧 64×64 灰度差分 → `future_change_type`（none/scroll/appear/disappear/text_change）、`future_intent`、`time_to_change`、低置信度 `label_confidence`；`future_component` 固定 `unknown` |
| 重复样本检测 | `training/predictor/build_dataset.py` | 当前帧 + 未来帧各 64-bit dHash，Hamming 距离默认 ≤2 视为重复并记入 `excluded.jsonl` |
| 无效帧过滤 | `training/predictor/build_dataset.py` | 过滤 `too_small` / `blank` / `flat` / `unreadable` |
| Session 级划分 | `training/predictor/build_dataset.py` | `sha256(f"{split_seed}:{session_id}") % 100` → <70 train / <85 val / 其余 test；同一 Session 不跨 split，写入 `splits.json` |
| 数据统计报告 | `training/predictor/build_dataset.py` | 输出 `stats.json` / `manifest.json`，含 `by_split`、`by_change_type`、`by_intent`、`excluded`、`skipped`、每 Session 统计；明确 `source="real_desktop"`、`label_source="weak_label"`、`label_method="auto_diff"`，并标注 `NOT human-annotated` |
| 数据可视化检查工具 | `training/predictor/visualize_dataset.py` | 读取 `labels.jsonl`，把 8 帧历史 + 当前帧 + 未来帧拼成 `preview.png`（当前蓝框、未来红框 + 标签信息） |
| 隐私保护 | `training/predictor/session_recorder.py` | `--privacy-exclude-rect x0,y0,x1,y1` 采集时涂黑；`--privacy-sensitive` 不启动采集、不落帧，只写元数据；AX 事件只记录 app/bundle/窗口标题 sha256 前 12 位/节点数/modal/loading，不记录控件正文 |
| 不覆盖已有产物 | 两个写出工具 | 输出目录若已存在且非空直接拒绝（`FileExistsError`），raw Session 目录同名也拒绝 |

说明：`weak_label` 来自帧差分，不是人工确认标签，不能当作真实标注或真实准确率使用。

## 2. 可复现命令与实测结果

环境：项目根 `/Users/zzy/Desktop/code/thunder-agent`；主 `.venv` Python 3.12 + Pillow/numpy；真实采集使用 `native/.build/release/thunder-agentd`。

### 2.1 自动化测试

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python -m pytest tests/test_predictor.py tests/test_predictor_phase3.py -q
# 13 passed
.venv/bin/python -m pytest -q
# 48 passed（训练侧全部测试）
```

新增测试文件 `training/tests/test_predictor_phase3.py`（9 项），覆盖：
- dry-run 采集目录结构、时间戳递增、黑框涂黑、敏感模式不落帧；
- fake daemon 子进程走真实 `capture` + `ax_snapshot` 路径、匿名化不写标题原文；
- 差分标签（none/appear/disappear/scroll）、无效帧判定、dHash；
- dry-run raw → 样本切片（history `(8,64,64) uint8`、frame/future `128×128`、`weak_label` 字段）、拒绝覆盖；
- 重复样本、纯黑帧、隐私 Session 过滤与 `excluded.jsonl` 原因；
- Session 划分确定性与 Session 级；
- 可视化 contact sheet 生成与非法样本报错。

### 2.2 真实桌面采集（短样本冒烟）

```bash
.venv/bin/python training/predictor/session_recorder.py \
  --out-root training/data/predictor_raw_phase3 --session-id phase3-real-01 \
  --app "SkyFree" --fps 5 --duration 5 \
  --daemon-bin native/.build/release/thunder-agentd --event-interval 0.5

.venv/bin/python training/predictor/build_dataset.py \
  --raw-dir training/data/predictor_raw_phase3 \
  --out training/data/predictor_real_phase3
```

实测结果（本机 2026-12-24）：

- 采集：5 秒 / 5 FPS，请求 25 帧，实际 25 帧，分辨率 1408×881，格式 JPEG；`mode=daemon`，无隐私涂黑、非敏感模式。
- 切片统计（`training/data/predictor_real_phase3/stats.json`）：
  - `n_sessions=1`、`n_samples=1`、`by_split={train:1, val:0, test:0}`；
  - `by_change_type={none:1}`、`by_intent={idle:1}`；
  - `skipped={missing_history:4, missing_future:2}`；
  - `excluded={invalid_frame:0, duplicate:5, privacy:0, no_frames:0, missing_file:0}`。
- 原因：这次测试时桌面基本静止，相邻样本当前帧/未来帧高度相同被去重；**仅 1 条真实弱标注样本，不足以训练或评估真实准确率**，只用于证明工具链端到端可用。
- 数据位置（均被 `.gitignore` 忽略，不提交）：`training/data/predictor_raw_phase3/`（原始帧 + 元数据）、`training/data/predictor_real_phase3/`（processed 数据集）。

### 2.3 可视化检查

```bash
.venv/bin/python training/predictor/visualize_dataset.py \
  --data-dir training/data/predictor_real_phase3 \
  --out training/outputs/predictor/phase3_preview.png --limit 4
```

实测输出：`training/outputs/predictor/phase3_preview.png`，`n_samples=1`，`sample_ids=["phase3-real-01-000010"]`，画布 786×106；同样被 `.gitignore` 忽略。

## 3. 风险与限制

1. 真实采集目前只跑了 1 个 5 秒静止 Session，样本量 1，标签只有 `none/idle`；真实可用数据集需要用户授权后采集多个时长更长、含真实操作的 Session（如切换窗口、打开菜单、滚动网页）。
2. 所有标签都是 `weak_label`（`auto_diff` 低置信度，0.32–0.55），`future_component` 目前统一 `unknown`；阶段四模型设计需明确只用弱标签做初版，不把弱标签当人工真值。
3. 隐私：真实屏幕可能含聊天/密码/文档内容；采集前应优先使用 `--privacy-sensitive` 元数据模式或 `--privacy-exclude-rect` 指定区域，原始帧仅保存在本机 ignored 目录。用户尚未明确同意长时间采集。
4. 采集依赖 macOS 屏幕录制与辅助功能权限（daemon 路径）；无权限时 `capture` 会失败并保留已采帧与错误事件，需先跑 `scripts/permissions_check.py`。
5. 本报告没有修改此前合成原型指标；此前 `docs/FIM-Predictor-1.0-阶段3-5-原型训练报告.md` 的验证集数字仍来自 synthetic，不能当真实成绩。

## 4. 待确认

- 是否接受阶段三工具链与这份交付报告？
- 若确认，是否进入阶段四“设计 FIM Predictor 1.0”？是否同意进行一次更长的真实桌面 Session 采集（需要说明采集时长与隐私黑框区域），还是仅基于弱标签设计文档与代码？