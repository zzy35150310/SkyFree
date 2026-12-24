# FIM Predictor 1.0 修复阶段 4：影子记录有界化与长跑内存回归（P1-1）

## 范围

本轮只处理最终审查中的 **P1-1：影子对比记录内存无上限**，没有修改模型权重、数据集、标签或数据划分，也没有进入下一阶段。

- 修改：`runtime/fim_predictor_v1.py`
- 修改：`training/predictor/final_audit.py`
- 新增测试：`runtime/tests/test_fim_shadow_memory.py`、`runtime/tests/test_fim_predictor_phase7.py`（追加 1 项）、`training/tests/test_predictor_final_audit.py`（替换 1 项为有界断言）
- 历史最终审查报告与旧审计产物保留不动；本文件只记录 P1-1 修复结果。

## 问题回顾（修复前，来自历史最终审查）

历史报告：`docs/FIM-Predictor-1.0-最终审查报告.md`；历史审计 JSON：`training/outputs/predictor/v1_final_audit/final_audit.json`（ignored 本地产物）。

| 项目 | 修复前实测 |
|---|---:|
| 观测次数 | 3000 |
| `ShadowComparisonTracker.records` 保留条数 | 3008（普通 list，永不裁剪） |
| `tracemalloc` 常驻 | 8.596 MB |
| 单条 record 常驻 | ≈2857.6 字节 |
| JSONL 体积 | 4.657 MB（≈1548.3 字节/条） |
| `close()` 后 | `records` 未清空 |

## 修复内容

1. `records` 改为 `collections.deque(maxlen=max_records)`，默认 `DEFAULT_SHADOW_MAX_RECORDS = 256`；只保留最近 256 条原始记录用于诊断。
2. 全量指标改由增量计数器维护（`n_compared`、事件匹配、变化检测、误报/漏报、MSE/时间误差/置信度/不确定性等）；`summary()` 不依赖被裁剪的 `records`，统计结果仍覆盖全部已结算的对比。
3. 待比较队列 `_pending` 增加上限，默认 `DEFAULT_SHADOW_MAX_PENDING = 256`；超限时丢弃最旧待比较项并记录 `pending_dropped`。
4. JSONL 日志增加字节上限，默认 `DEFAULT_SHADOW_LOG_MAX_BYTES = 10 * 1024 * 1024`（10 MiB）；达到上限后 **停止追加**，不删除、不覆盖已有日志内容，并在摘要中显式给出 `log_truncated`、`log_skipped`、`log_bytes_written`、`log_lines_written`、`log_max_bytes`。
5. `V1PredictorRuntime.close()` 调用 `tracker.close()`，清空内存中的 `records` 与 `_pending`；全量计数器保留，关闭后仍可读统计摘要。
6. `V1PredictorRuntime` 新增可配置参数：`shadow_max_records`、`shadow_log_max_bytes`、`shadow_max_pending`；预测结果中的 `shadow_compared` 改为累计对比数 `tracker.n_compared`（语义与修复前一致）。
7. `training/predictor/final_audit.py` 的第 5 节改为测量有界状态：输出 `n_compared_total`、`n_records_retained/max_records`、`records_trimmed`、`log_bytes/log_max_bytes`、`log_truncated/log_skipped`、`records_bounded/log_bounded`，并用有界容量计算投影（不再把内存按次数线性外推）。

## 证据与数字

### 1. 真实 250K 运行时审计（synthetic 探针，只验证内存/容量）

复现命令（输出目录必须为空；重新运行请换一个新目录）：

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python training/predictor/final_audit.py \
  --data-dir training/data/predictor_temporal_v2_small \
  --real-dir training/data/predictor_real_phase3 \
  --checkpoint models/fim-predictor-1.1/fim-predictor-1.1-250k.pt \
  --onnx models/fim-predictor-1.1/fim-predictor-1.1-250k.onnx \
  --out-dir training/outputs/predictor/v1_fix4_shadow_bounded_audit_rerun \
  --shadow-observations 2000 --inference-iters 3000
```

本轮实际产物：`training/outputs/predictor/v1_fix4_shadow_bounded_audit/final_audit.json` 与 `final_audit.md`（ignored 本地目录）。

| 指标 | 修复后实测（2000 次观测） |
|---|---:|
| `n_compared_total` | 2008 |
| `n_records_retained / max_records` | **256 / 256** |
| `records_trimmed` | 1752 |
| `n_pending / max_pending` | 2 / 256（丢弃 0） |
| `tracemalloc_current_mb` | **0.95 MB**（峰值 1.217 MB） |
| 单条保留记录 | 3710.2 字节（`records` 有界后固定 256 条） |
| JSONL 体积 | 3,106,726 / 10,485,760 字节（2008 行，跳过 0，`log_truncated=false`） |
| JSONL 字节/行 | 1547.2（与修复前 1548.3 同量级） |
| `observe` 延迟 first500 p50/p95 | 3.670 / 4.770 ms |
| `observe` 延迟 last500 p50/p95 | 3.849 / 4.894 ms |
| 有界容量投影（2/5/30 fps，1h/24h） | 内存恒为 0.95 MB（受 256 条上限约束）；JSONL 上限 10.49 MB |

注意：修复前 8.596 MB 对应 3000 次观测，修复后 0.95 MB 对应 2000 次观测；由于 records 已成为固定 256 条上限，继续增加观测不会让常驻记录线性增长。延迟数字只说明本窗口未观察到明显漂移，不是性能提升承诺。

### 2. 日志达到上限后的行为（真实 250K ONNX，紧凑上限）

复现命令（在仓库根目录）：

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python - <<'PY'
import json, tempfile
from pathlib import Path
from PIL import Image, ImageDraw
from runtime.fim_predictor_v1 import V1PredictorRuntime

def img(i):
    im = Image.new('RGB', (64, 64), (40, 60, 80))
    d = ImageDraw.Draw(im)
    d.rectangle((2 + (i % 30), 4, 20 + (i % 30), 25), fill=(220, 200, 40))
    return im

with tempfile.TemporaryDirectory(prefix='skyfree_fix4_cap_') as td:
    log = Path(td) / 'shadow.jsonl'
    rt = V1PredictorRuntime(
        backend='onnx', shadow_log_path=log, shadow_horizon_s=0.5,
        shadow_max_records=32, shadow_log_max_bytes=65536, shadow_max_pending=8,
    )
    for i in range(300):
        rt.observe(img(i), ts=i * 0.5)
    s = rt.summary()['shadow']
    print(json.dumps({
        'n_compared': s['n_compared'],
        'records': s['n_records_retained'],
        'records_trimmed': s['records_trimmed'],
        'log_bytes': s['log_bytes_written'],
        'log_max_bytes': s['log_max_bytes'],
        'log_lines': s['log_lines_written'],
        'log_skipped': s['log_skipped'],
        'log_truncated': s['log_truncated'],
        'file_bytes': log.stat().st_size,
    }, ensure_ascii=False))
    rt.close()
PY
```

实测输出：`n_compared=299`、`n_records_retained=32/32`、`records_trimmed=267`、`log_bytes_written=65017/65536`、`log_lines_written=42`、`log_skipped=257`、`log_truncated=true`、`file_bytes=65017`。达到上限后只停止追加，旧日志内容保留。

### 3. 单元测试与回归测试

```bash
cd /Users/zzy/Desktop/code/thunder-agent
.venv/bin/python -m pytest runtime/tests services/mobile/tests -q -o addopts="" --disable-warnings
# 59 passed, 8 warnings

cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python -m pytest tests -q -o addopts="" --disable-warnings
# 88 passed, 67 warnings
```

新增/更新测试覆盖：

- `runtime/tests/test_fim_shadow_memory.py`：
  - 默认上限存在（256 条 / 256 pending / 10 MiB 日志）；
  - 40 次输入、`max_records=5` 时保留 5 条、裁剪 33 条，但 `summary()` 的 11 个指标与无裁剪对照组完全一致；
  - `max_log_bytes=4096` 时日志不超过 4096 字节，`log_truncated=true` 且 `log_skipped>0`；
  - `max_pending=3` 时 10 次入队只保留 3 条，`pending_dropped=7`；
  - 660 次长跑、`max_records=16`、`max_log_bytes=8192`：对比 658 次、保留 16 条、裁剪 642 条，`tracemalloc` 增量断言 `< 1,000,000` 字节、峰值 `< 2,000,000` 字节通过。
- `runtime/tests/test_fim_predictor_phase7.py`：真实运行时接入路径下验证 `shadow_max_records=3`、`shadow_log_max_bytes=4096` 生效，`close()` 后 `len(records)==0` 且 `n_compared` 统计保留。
- `training/tests/test_predictor_final_audit.py`：审计函数在 `max_records=8`、`max_log_bytes=32768` 下输出 `records_bounded=True`、`log_bounded=True`、裁剪与截断标记，并验证 1h/24h 内存投影不再随观测数线性增长。

## 范围与限制

- 本轮只修复 P1-1，**没有改变模型准确率**；上述运行全部使用 synthetic 帧或构造探针，不能当作真实世界准确率。
- `records` 有界后，`tracker.records` 只保留最近 256 条原始记录；需要历史明细时请从 JSONL 日志读取（日志达到 10 MiB 上限后不再追加，后续明细只保留在计数器聚合中）。
- 日志策略是“达到上限停止追加”，不是磁盘轮转；不会删除或覆盖已有日志，但超过上限后的新记录不会落盘，只计入聚合指标。
- 仍未解决：真实人工标注仍为 0、真实独立 Session 不足、P0-4 时间头仍弱于固定常数、P1-3 预测文本仍可能进入规划器摘要、小时级真实 `general_runner` 长跑尚未实测。

## 待确认

请确认下一步优先做哪项：

1. **P1-3**：把未校准 v1 预测文本从 planner 的 `video_summary` 中移除，或强制加“仅日志/不可信”标记；
2. **真实数据采集与人工标注**：补齐 ≥20 条独立真实 Session，解决 synthetic-only 评测问题；
3. 其他模型阶段（如 P0-4 时间头、1M 参数档或新架构方案）。

确认前不进入下一阶段，也不创建新的定时任务。