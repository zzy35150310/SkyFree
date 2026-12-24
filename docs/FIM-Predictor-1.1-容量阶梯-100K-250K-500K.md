# FIM Predictor 1.1 容量阶梯：100K / 250K / 500K 模型筛选

- 日期：2026-12-24
- 范围：新增 motion 容量阶梯预设，完成 10 轮 synthetic 小规模筛选，不改运行时默认、不改数据集/标签/划分、不覆盖旧 checkpoint。
- 数据声明：训练与验证全部来自 `training/data/predictor_temporal_v2_small`，`source=synthetic`、`label_source=synthetic`，train 800 / val 200；**不是真实世界准确率**。真实人工标注仍为 0。

## 1. 本次完成

1. 将 `MotionStructuredFIMPredictor` 的 CNN 通道、GRU hidden、fusion 维度、motion 嵌入维度参数化；旧 `structured` / `motion` 默认配置与旧 checkpoint 保持兼容。
2. 新增三档容量预设：
   - `motion_100k` / 别名 `100k`：`enc_channels=(24,48,64)`，`hidden=88`，`fusion_dim=88`，`motion_dim=16`
   - `motion_250k` / 别名 `250k`：`enc_channels=(32,64,96)`，`hidden=160`，`fusion_dim=160`，`motion_dim=24`
   - `motion_500k` / 别名 `500k`：`enc_channels=(40,80,128)`，`hidden=244`，`fusion_dim=244`，`motion_dim=32`
3. `train_v1.py --variant` 支持上述三档；`save_checkpoint` 写入 `enc_channels` / `fusion_dim` / `motion_dim`，`load_checkpoint` 可还原容量配置。
4. 新增 `training/tests/test_predictor_capacity.py`（4 项测试）：预设/别名、参数量与输出形状、反向传播与 checkpoint 往返、训练 CLI 参数。

## 2. 模型容量与推理成本

| 档位 | 参数量 | 参数量相对 58K | ONNX 字节 | CPU Torch 中位 / P95 | ONNX CPU 中位 / P95 | ONNX 最大误差 |
|---|---:|---:|---:|---:|---:|---:|
| 58K 对照 `motion` | 58,405 | 1.0× | 292,509 | 1.1271 / 1.4437ms | 1.0246 / 1.1695ms | 4.8e-07 |
| 100K `motion_100k` | 101,901 | 1.74× | 466,334 | 1.7223 / 2.5150ms | 1.7742 / 2.1733ms | 7.2e-07 |
| 250K `motion_250k` | 251,453 | 4.31× | 1,064,334 | 2.1536 / 3.3208ms | 1.9817 / 2.9671ms | 6.0e-07 |
| 500K `motion_500k` | 498,517 | 8.54× | 2,052,370 | 2.6365 / 3.1678ms | 2.7946 / 3.2195ms | 4.8e-07 |

说明：延迟为 batch=1、CPU 单线程的 `train_v1.py` 内置测量；ONNX 与 PyTorch 一致性均优于 `1e-5`。

## 3. 同配置 10 轮 synthetic 筛选

所有运行使用相同数据、seed 42、batch 64、lr 1e-3、threads 2、10 epochs，顺序执行。

| 档位 | best epoch | val_loss | joint_acc | change acc | component acc | intent acc | state MSE | time MAE | ECE joint | 10 轮训练耗时 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 58K 对照 | 9 | 4.540933 | 0.175 | 0.340 | 0.575 | 0.395 | 0.031452 | 0.265169 | 0.150400 | 34.01s |
| 100K | 9 | 4.429164 | 0.175 | 0.345 | 0.580 | 0.405 | 0.029543 | 0.264002 | 0.167767 | 53.25s |
| 250K | 9 | **3.955067** | 0.265 | 0.405 | **0.650** | 0.505 | 0.026690 | **0.262725** | 0.167297 | 77.24s |
| 500K | 9 | 4.027976 | **0.320** | **0.470** | 0.620 | **0.550** | **0.023166** | 0.265903 | **0.106167** | 111.62s |

Persistence 基线：`joint_acc=0.060`、`time_mae=0.339000`。

观察：

- 同为 10 轮时，250K / 500K 的 `joint_acc` 相较 58K 明显提升（0.175 → 0.265 / 0.320）；100K 与 58K 打平。
- 500K 的事件分类 `joint_acc`、`change acc`、`intent acc`、`state_mse` 和 ECE joint 最好；250K 的 `val_loss`、`component acc`、`time MAE` 最好。
- 500K 训练耗时约为 58K 的 3.3×，ONNX 文件约为 7.0×；收益与成本均已量化。
- 这里只是 10 轮小规模筛选，不能与阶段 2 的 58K 46 轮结果直接横比；所有数字均为 synthetic，不代表真实世界准确率，整体仍为 NO-GO。

## 4. 内存占用（训练进程 `/usr/bin/time -l` 峰值）

| 档位 | 峰值 RSS | 峰值 footprint | 总 real 时间 |
|---|---:|---:|---:|
| 58K 对照 | 499.06 MiB | 547.16 MiB | 37.24s |
| 100K | 559.30 MiB | 701.63 MiB | 57.20s |
| 250K | 679.75 MiB | 827.61 MiB | 80.69s |
| 500K | 765.70 MiB | 953.38 MiB | 115.24s |

全部进程无 OOM、无错误退出；500K 峰值 RSS 仍低于 1GB。

## 5. 产物与复现

新产物目录（均在 `.gitignore` 的 `training/outputs/` 下，不覆盖旧目录）：

- `training/outputs/predictor/capacity_screen_58k_e10/`
- `training/outputs/predictor/capacity_screen_100k_e10/`
- `training/outputs/predictor/capacity_screen_250k_e10/`
- `training/outputs/predictor/capacity_screen_500k_e10/`

每个目录均含 `fim_predictor_v1_best.pt`、`fim_predictor_v1.onnx`、`metrics.json`、`train_log.jsonl`。

复现命令（示例，其他档位替换 `--variant` 与 `--run-dir` 即可）：

```bash
cd /Users/zzy/Desktop/code/thunder-agent/training
.venv/bin/python predictor/train_v1.py \
  --variant motion_500k \
  --run-dir outputs/predictor/capacity_screen_500k_e10 \
  --train-dirs data/predictor_temporal_v2_small \
  --val-dirs data/predictor_temporal_v2_small \
  --epochs 10 --batch-size 64 --seed 42 --patience 4 --threads 2 \
  --onnx-iters 50 --latency-iters 50
```

测试结果：

```text
cd training && .venv/bin/python -m pytest tests -q -o addopts="" --disable-warnings
82 passed, 67 warnings in 12.27s

cd . && .venv/bin/python -m pytest runtime/tests/test_fim_predictor_phase7.py -q -o addopts="" --disable-warnings
9 passed, 8 warnings in 2.38s
```

## 6. 待确认

- 是否对 250K / 500K 继续做更长轮次（如 30–50 epochs）筛选，并补跑 `fix_audit` 检查 OOD/置信度；
- 是否将其中一档接入独立实验运行时（当前运行时默认仍为旧 `v1_phase5_en`，未替换）；
- 真实人工标注仍为 0，仍需真实场景采集与人工标注才能判断容量提升是否转化为真实效果。