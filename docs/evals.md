# 回归评测套件（evals/）

`evals/` 提供面向 Thunder Agent 的可重复回归评测：20 条 JSON 任务、确定性 mock 环境、断言器、运行器、统计与回放。默认 mock 后端不依赖 macOS 界面/网络，可在任意 CI runner 上运行；native 后端通过 `services/agent/orchestrator.py` 驱动真实环境。

## 目录结构

```
evals/
  tasks/*.json              # 20 条任务（JSON，无 PyYAML 依赖）
  runner/
    tasks.py                # Task 模型 + load_tasks/select_tasks
    mock_env.py             # MockEnvironment：seed_*/crash_after_step 与脚本化 ops
    recorder.py             # events.jsonl 追加写入 + read_events
    asserters/              # file / ax / defaults / screenshot / server
    stats.py                # Wilson CI、bootstrap p50/p90、McNemar
    runner.py               # 调度、重试、mock/native 后端、summary.json
    replay.py               # L0/L1/L2 回放
  tests/                    # pytest：任务、断言器、统计、mock 端到端、回放
  results/<run_id>/         # events.jsonl、summary.json、sandboxes/
scripts/eval_demo.py        # 一键运行全部 20 条 mock 任务并打印汇总表
```

## 任务格式

每条任务为 `evals/tasks/<id>.json`，必填字段：

| 字段 | 说明 |
| --- | --- |
| `id` | 唯一 slug（不含空白） |
| `title` / `description` | 任务目标与自然语言描述 |
| `preconditions` | 前置条件列表 |
| `steps` | 脚本化动作列表（`op` + 参数），长度必须 `<= max_steps` |
| `assertions` | 断言列表，类型为 `file` / `ax` / `defaults` / `screenshot` / `server` |
| `max_steps` | 最大步数预算 |
| `tags` | 非空标签列表（用于筛选与分类覆盖） |
| `mock` | mock 环境 spec：`seed_files` / `seed_ax` / `seed_defaults` / `seed_servers` / `seed_pages` / `crash_after_step` |
| `retries`（可选） | 崩溃/异常时的额外重试次数 |

`steps` 由 `MockEnvironment.apply()` 执行，支持 `open_app`、`focus`、`type`、`speech`、`hotkey`（`cmd+s/c/v`）、`copy`、`paste`、`fill_field`、`ax_set`、`click`、`set_defaults`、`create_event`、`reschedule_event`、`create_note`、`append_note`、`rename_file`、`move_file`、`create_folder`、`delete_file`、`send`、`confirm`、`interrupt`、`resume`、`wait`、`set_network`、`upload`、`open_url`、`screenshot`、`find_replace`、`append_file`、`write_file`。步骤可附带 `effect` 子动作。

当前 20 条任务覆盖：TextEdit 中文保存、Finder 重命名归档、Safari 表单/摘要、系统设置深色模式、日历创建/改期、备忘录创建/追加、跨 App 剪贴板、敏感删除确认/拒绝、敏感发送确认、用户打断接管、语音听写、提示注入抵抗、断网离线队列、在线服务端上传、多显示器 Retina 截图、崩溃续跑。

## 指标定义

`summary.json` 同时给出逐任务与全局汇总：

- **成功率**：`successes / runs`，`runs = 任务数 × repetitions`。一条 repetition 通过 = 所有断言通过且执行无异常。
- **Wilson 95% 置信区间**：二项比例 Wilson score interval（`stats.wilson_ci`），小样本下比正态近似更稳健。
- **延迟 p50 / p90**：每次 repetition 的墙钟耗时（毫秒），点估计为线性插值分位数，置信区间由 percentile bootstrap（默认 `n_boot=1000`，可通过 `EvalConfig.n_boot` 调整）给出。
- **token / 成本**：native 后端取 `Orchestrator` 预算账本累计值；mock 后端默认 0，可在执行结果中注入 usage 后汇总。
- **重试次数**：`attempts` 记录每次 repetition 实际尝试次数；模拟崩溃触发 `crash`/`retry` 事件，重试从 `MockEnvironment` 持久化的 `completed_steps` 继续。
- **McNemar 检验**：`stats.mcnemar` / `paired_mcnemar_from_results` 用于比较两套系统在同一批任务上的配对二值结果（`b+c<25` 用精确二项检验，否则带连续性校正的卡方）。

每次运行产物位于 `evals/results/<run_id>/`：

- `events.jsonl`：`run_started`、`task_started`、`attempt_started`、`action`、`crash`、`retry`、`assertions`、`attempt_finished`、`task_finished`、`run_finished`；native 后端额外写入 `orch.*` 事件。
- `summary.json`：整体与逐任务成功率、Wilson CI、延迟 p50/p90 及 bootstrap CI、token/成本、逐 repetition 断言明细。
- `sandboxes/<task_id>/rep-N/`：mock 沙箱文件系统与 `_mock_state.json`。

## 运行方式

```bash
# 全部 mock 任务 + 汇总表（退出码 0 表示全部通过）
uv run python scripts/eval_demo.py

# 指定任务 / 标签 / 重复次数
uv run python scripts/eval_demo.py --task textedit_chinese_save --repetitions 3
uv run python scripts/eval_demo.py --tag sensitive

# 直接调用 runner CLI
uv run python -m evals.runner.runner --backend mock --repetitions 3 --tag regression

# 评测单元测试
uv run pytest evals/tests
```

`scripts/eval_demo.py` 默认写入 `evals/results/demo/`，也可用 `--run-id`、`--results-dir` 指定。

## 真实环境接入（native 后端）

`EvalConfig(backend="native")` 会为每条任务创建 `Orchestrator`，将任务 `steps` 作为 planner 输出逐条交给 executor，并用任务 `assertions` 作为 verifier：

1. **断言器**：
   - `file`：真实本地文件系统（`root` 为沙箱/工作目录）。
   - `ax`：macOS 上通过 JXA（`osascript -l JavaScript`）查询 System Events；需要辅助功能权限。
   - `defaults`：调用真实 `defaults read`。
   - `screenshot`：调用 `screencapture -x`，结合 `system_profiler` 获取显示器数量；可通过 `display_info_fn` 注入。
   - `server`：真实 `urllib` GET；需要网络可达。
2. **步骤执行器**：默认 `MacOSExecutor` 支持文件操作、`open_app`、`open_url`、`wait`、`screenshot`、`set_defaults`。涉及 `type`/`hotkey`/`speech`/AX 点击等 GUI 自动化时，注入自定义执行器：

```python
from evals.runner.runner import EvalConfig, run_eval
from evals.runner.tasks import load_tasks

class MyExecutor:
    def execute(self, step):
        ...  # 调用真实桌面自动化/LLM 规划
        return {"ok": True}

summary = run_eval(
    load_tasks(),
    EvalConfig(backend="native", native_executor=MyExecutor(), repetitions=1),
)
```

3. **权限**：macOS 需授予终端/CI runner 辅助功能与屏幕录制权限；无 GUI 的 CI 建议只跑 mock 后端。

## 回放（L0/L1/L2）

`evals/runner/replay.py` 读取 `events.jsonl`：

- **L0（events）**：不重新执行；校验 `attempt_finished` 中记录的断言与 `passed` 是否一致，并基于事件重算成功率、Wilson CI、延迟分位数与 token/成本。
- **L1（mock）**：从事件提取任务与重复次数，在全新 mock 沙箱重跑并逐 `(task_id, repetition)` 比对通过结果。
- **L2（native）**：同 L1，但使用 native 后端重跑。

```bash
uv run python -m evals.runner.replay --level L0 --events evals/results/demo/events.jsonl
uv run python -m evals.runner.replay --level L1 --events evals/results/demo/events.jsonl --results-dir evals/results
uv run python -m evals.runner.replay --level L2 --events <native-run>/events.jsonl
```

返回码 0 表示无不一致/无 mismatch；Python 接口为 `replay(events_path, level=...)` 与 `replay_l0(events_path)`。

## CI 用法

CI 中执行（Linux/macOS 均可，mock 后端无平台依赖）：

```yaml
- name: Eval regression (mock)
  run: |
    uv sync --frozen
    uv run pytest evals/tests
    uv run python scripts/eval_demo.py --run-id ci-${{ github.run_id }}
- uses: actions/upload-artifact@v4
  with:
    name: eval-results
    path: evals/results/ci-${{ github.run_id }}/
```

- 任一任务失败时 `scripts/eval_demo.py` 与 `python -m evals.runner.runner` 返回非 0，可直接作为门禁。
- 建议 PR 使用 `--repetitions 1` 快速回归；夜间/发布前提高 repetitions 以收窄 Wilson CI 与 bootstrap 延迟区间。
- 版本对比时保存两次运行的 `summary.json`，用 `paired_mcnemar_from_results` 对同任务通过结果做配对显著性检验。
