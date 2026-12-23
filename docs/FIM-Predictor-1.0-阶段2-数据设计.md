# FIM Predictor 1.0 · 阶段二数据采集与数据集设计

- 日期：2026-12-23
- 状态：设计稿（对应任务书阶段二）
- 目标：训练「根据最近 8 帧屏幕历史预测 1 秒后 UI 变化」的轻量时序视觉模型。
- 初期参数：5 FPS 采样、8 帧历史输入、预测 1 秒后未来、128×128 输入图；训练帧用 JPEG 存盘，控制磁盘占用。

## 1. 数据集目录结构

```text
fim_predictor_data/
├── raw/                              # 原始录屏帧（JPEG，只增不改）
│   └── <session_id>/
│       ├── session.json              # session 元数据（应用、起止时间、分辨率、fps、隐私掩码）
│       ├── frames/
│       │   └── 000000.jpg ...        # 5 FPS 连续帧，JPEG quality≈85
│       └── events.jsonl              # 可选：窗口/应用/UI 事件时间戳
├── processed/                        # 切片后的训练样本
│   └── <dataset_version>/
│       ├── samples/
│       │   └── <sample_id>/
│       │       ├── frame.jpg         # 当前帧（未来预测输入基准）
│       │       ├── history.npy       # 8×64×64 uint8 历史灰度帧
│       │       ├── future.jpg        # 1 秒后未来帧 128×128 RGB
│       │       └── meta.json         # 单样本完整元数据（见 JSON Schema）
│       ├── labels.jsonl              # 每行一个样本记录（与 meta.json 一致）
│       ├── splits.json               # session 级 train/val/test 划分及随机种子
│       ├── stats.json                # 数据集统计报告
│       └── manifest.json             # 数据集版本、参数、来源、去重指纹
├── annotations/                      # 人工修正标签（不覆盖自动标签）
│   └── corrections.jsonl             # {sample_id, labels, label_source: "human", annotator, confidence, note}
└── excluded/                         # 敏感/无效样本清单（含原因）
    └── excluded.jsonl
```

## 2. 单样本 JSON Schema

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "FIMPredictorSample",
  "type": "object",
  "required": [
    "id", "session_id", "split", "source",
    "history", "frame", "future", "dt_seconds",
    "labels", "label_source", "label_confidence",
    "raw_ref", "processed_ref", "meta"
  ],
  "properties": {
    "id": {"type": "string"},
    "session_id": {"type": "string"},
    "split": {"enum": ["train", "val", "test"]},
    "source": {"enum": ["real_desktop", "synthetic", "weak_label"]},
    "history": {"type": "string", "description": "8×64×64 uint8 npy 相对路径"},
    "frame": {"type": "string"},
    "future": {"type": "string"},
    "dt_seconds": {"type": "number", "minimum": 0.1, "maximum": 5.0},
    "raw_ref": {"type": "string", "description": "原始帧目录与会话 ID 的对应"},
    "processed_ref": {"type": "string"},
    "labels": {
      "type": "object",
      "required": ["future_change_type", "future_component", "future_intent", "time_to_change"],
      "properties": {
        "future_change_type": {"type": "string"},
        "future_component": {"type": "string"},
        "future_intent": {"type": "string"},
        "time_to_change": {"type": "number", "minimum": 0.0, "maximum": 5.0}
      }
    },
    "label_source": {"enum": ["human", "synthetic", "weak_label", "auto_diff"]},
    "label_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    "meta": {
      "type": "object",
      "properties": {
        "app": {"type": "string"},
        "scenario": {"type": "string"},
        "bg": {"enum": ["real", "synth"]},
        "seed": {"type": "integer"},
        "window_changed": {"type": "boolean"},
        "privacy_masked": {"type": "boolean"},
        "dedup_hash": {"type": "string"}
      }
    }
  }
}
```

实现期字段可先按该 Schema 落盘，旧合成数据集（`training/data/*`）只作为 `source=synthetic` 的基线数据，不混入 `real_desktop`。

## 3. 采集流程（macOS）

1. **会话启动**：为每个应用场景创建独立 `session_id`（时间戳 + 应用名 + 随机后缀），写入 `session.json`。
2. **连续抓屏**：通过 `thunder-agentd` 的 `capture` 协议以 5 FPS 抓整屏，JPEG（quality≈85）写入 `raw/<session_id>/frames/`；每帧写 `timestamp`（Unix 秒，保留 6 位小数）。
3. **事件记录**：同步记录前台应用、窗口标题哈希、窗口变化/弹窗等事件到 `events.jsonl`（不写窗口内容全文）。
4. **隐私处理**：采集前按窗口列表打码/排除敏感窗口（密码管理器、聊天窗口、含 token 的终端等）；被排除的帧记入 `excluded/excluded.jsonl` 并跳过，不进入 processed。
5. **切片与配对**：按 5 FPS 取 `t` 为基准，`history = [t-1.4s .. t]` 最近 8 帧（间隔 0.2s），`future = t+1.0s` 单帧；时间戳不齐时用最近邻对齐，缺失超过 1 帧则该样本丢弃。
6. **自动基础标签**：用帧差分/AX 变化自动生成 `weak_label`/`auto_diff` 标签，`label_source` 必须如实标记，禁止写成 `human`。
7. **去重与质检**：对 `(history[-1], future)` 计算感知/像素哈希，近似重复样本只保留一个；检查黑帧、静止长段、尺寸错误、时间戳跳变，输出 `stats.json`。
8. **划分**：`splits.json` 按 `session_id` 隔离划分 train / val / test（同一 session 的所有样本只落在一个 split），固定随机种子；真实测试集独立录制，不与训练/验证共用 session。
9. **人工修正**：在 `annotations/corrections.jsonl` 追加人工标签，记录 `label_source=human`、标注人、置信度、备注；保留自动标签原值，不覆盖原始记录。

## 4. 标注规范

- `future_change_type`：未来 1 秒内主要变化，取 `none / appear / disappear / text_change / focus / modal / loading / scroll / selection` 之一；跨多类时取影响面积最大且最可操作的一类。
- `future_component`：主要变化发生的组件：`button / textfield / searchbox / menu / item / link / dialog / canvas / unknown`。
- `future_intent`：预测用户/系统下一步意图：`idle / type / click / scroll / wait / confirm / dismiss / navigate`。
- `time_to_change`：从基准帧到首次显著变化的时间（秒），0 表示 1 秒内无变化或无法确定；固定 1 秒预测任务可写 1.0。
- `label_confidence`：自动标签 ≤0.6；人工确认可标 0.9~1.0；有争议样本标低置信并进入复核队列。
- 禁止把自动标签伪装成真实人工标注；`source=synthetic`、`weak_label`、`real_desktop` 必须分开报告指标。

## 5. 数据来源与场景

各录制一段（真实 Session，独立于训练/验证）：Finder、Safari、VS Code、系统设置、TextEdit、Dock；覆盖文件操作、页面切换、编辑器操作、窗口开关、滚动、加载动画、弹窗、遮挡、未知组件。

## 6. 与现有 FIM v2 的边界

- 现有 `training/synth.py` + `data/mix_en|mix_zh` 是 `synthetic` 数据，可作为 Predictor 1.0 的离线冒烟/基线训练，不得计入真实世界准确率。
- 现有 `training/collect.py` 可复用抓屏协议，但 Predictor 数据集需要新增 Session 管理、切片配对、隐私排除、去重质检与 `label_source` 字段；不修改原 FIM v2 训练流程。