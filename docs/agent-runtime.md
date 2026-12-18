# Thunder Agent Runtime

Python sidecar for the desktop agent: local 24fps frame diff, changed-region
crops, 4096-entry action codebook, Fitts/Bezier motion decoding, multi virtual
cursor scheduling, sub-agent worker pool and DeepSeek thinking-mode verification.

All OS-specific capture / execution is behind replaceable callables, so the
runtime is fully unit-testable without macOS private APIs.

## Module map

```mermaid
flowchart LR
    subgraph Capture["Capture (24fps, replaceable)"]
        SRC[Screen frames] --> MB[FrameMailbox<br/>latest frame only]
    end

    subgraph Runtime["runtime/"]
        MB --> DIFF[diff.py<br/>dHash + 16x9 tile MSE<br/>connected regions]
        DIFF --> CROP[crop.py<br/>SceneCanvas + crop_regions]
        CROP --> OBS[Observation<br/>regions + crops]
        OBS --> PLAN[Planner / Worker pool]
        PLAN --> CB[packages/protocol/codebook.py<br/>4096 action codes]
        CB --> MOTION[motion.py<br/>Fitts + cubic Bezier<br/>60-120Hz points]
        MOTION --> CURSOR[cursor.py<br/>N virtual cursors<br/>claims / conflicts / rate limit]
        CURSOR --> EXEC[Executor adapter<br/>AX parallel / CGEvent serial]
    end

    subgraph Agent["services/agent/"]
        ORCH[orchestrator.py<br/>state machine + epoch + budget + JSONL]
        POOL[workers/pool.py<br/>semaphore / deadline / dedupe]
        LLM[llm.py<br/>OpenAI-compatible adapter<br/>fake mode / JSON retry]
        VER[verifier.py<br/>thinking verify + shadow verify]
        ORCH --> POOL --> LLM
        ORCH --> VER --> LLM
        ORCH --> PLAN
        ORCH --> EXEC
    end

    subgraph Protocol["packages/protocol/"]
        SCHEMA[*.schema.json<br/>Observation / Action / Event / Confirm / Region]
    end

    OBS -.-> SCHEMA
    CB -.-> SCHEMA
    ORCH -.-> SCHEMA
```

## 1. Frame differencing (`runtime/diff.py`)

- Inputs: `GrayFrame(width, height, data: bytes)`, PIL images, or
  `(width, height, bytes)` tuples. Pure stdlib, no native deps.
- **dHash** (`dhash`): 8x8 horizontal gradient hash, Hamming distance via
  `int.bit_count`. `dhash_skip_threshold` is a fast gate for identical frames.
- **Grid MSE** (`grid_mse`): default 16x9 tiles, normalized MSE in `[0, 1]`.
- **Regions** (`diff_frames`): tiles above `mse_threshold` are grouped into
  8-connected components, converted to pixel bboxes with `padding`, filtered by
  `min_area`, then merged when their gap is `<= merge_gap`. Output is
  `DiffResult(changed, dhash_hamming, tiles, regions)`.
- **FrameMailbox**: thread-safe, overwrites the latest frame only; consumers use
  `wait_for_new(after_seq, timeout)` and never process stale backlogs.

## 2. Changed-region crops (`runtime/crop.py`)

- `crop_regions(frame, regions, padding=0)` clips to frame bounds and returns
  `CropPatch(region, PIL image, rgb_bytes)` with PNG/JPEG helpers.
- `SceneCanvas(width, height)` keeps a persistent composite; `update(frame,
  regions)` pastes only the changed regions and reports `patch_count` /
  `updated_pixels`, avoiding full-frame copies each tick.

## 3. Action codebook (`packages/protocol/codebook.py`)

12-bit code: `code = (opcode << 8) | (target << 4) | param`, range `0..4095`.

| Field | Bits | Meaning |
|---|---|---|
| opcode | 4 (0-15) | `noop, move, click, double_click, right_click, scroll, type, key, drag, wait, confirm, cancel, focus, select, paste, done` |
| target | 4 (0-15) | `0=self, 1=screen_center, 2=focused_window, 3=last_region, 4..15=region slot 0..11` |
| param | 4 (0-15) | opcode-specific parameter (scroll amount, key modifier, wait ticks...) |

`encode/decode` round-trip all 4096 entries. `ActionCode.tokens()` renders a
compact 1-3 token form (`["click", "t4", "p3"]`), decoded by `decode_tokens`.

JSON Schemas in `packages/protocol/`:

- `observation.schema.json` — frame metadata, up to 12 regions, cursor ids, takeover flag.
- `action.schema.json` — `action_id`, `code` (0-4095), optional cursor/region/wait/confirm.
- `event.schema.json` — JSONL log record: `event_id, run_id, epoch, type, timestamp_ms, payload`.
- `confirm.schema.json` — sensitive-action confirmation request and risk level.
- `region.schema.json` — bbox `{x, y, w, h}` plus optional window/score/kind.

Pydantic mirrors live in `packages/protocol/models.py`.

## 4. Motion decoding (`runtime/motion.py`)

- `fitts_duration(D, W) = clamp(a + b * log2(D/W + 1), 0.08s, 1.5s)`.
- Cubic Bezier with perpendicular control-point offsets and interior jitter
  tapered to zero at both endpoints (endpoints are exact).
- Sampling `hz` is restricted to `60..120`; output `MotionPlan(points, duration_s,
  hz, distance, target_width)` where each point is `(x, y, t)` in seconds.

## 5. Multi virtual cursors (`runtime/cursor.py`)

- `CursorManager` owns N `VirtualCursor`s, each with backend (`ax` / `cg`),
  position and token-bucket `RateLimiter`.
- **Claims**: `claim(cursor_id, region_id, bbox, window_id)` rejects overlaps
  with other cursors' claims (`bbox_overlap`) and same-window claims
  (`same_window`) via `CursorConflictError`.
- **Conflict detection** (`detect_conflicts`): pairwise bbox overlap or identical
  `window_id`.
- **Scheduling** (`plan`):
  - AX actions run in parallel per-cursor lanes (`ax-<cursor>`).
  - CGEvent actions are serialized in one global `cg-global` lane.
  - Conflicting actions (overlap / same window) never overlap in time.
  - Per-cursor rate limiting spaces starts; planning is repeatable because
    limiter state is snapshotted and restored.
  - **User takeover** (`set_user_takeover(True)`) pauses all cursors:
    `plan()` returns `paused=True` with no entries. `resume()` clears it.

## 6. Worker pool and LLM adapter

`services/agent/workers/pool.py`:

- `asyncio.Semaphore(max_concurrency)` caps concurrent workers.
- Per-task deadline via `asyncio.wait_for`; timeouts return
  `WorkerResult(ok=False, timed_out=True)`.
- Request dedupe: same `key` shares one in-flight task; optional completed cache.
- `submit_llm(...)` runs non-thinking JSON tasks with validator + retry.

`services/agent/llm.py`:

- OpenAI-compatible `/chat/completions` via `httpx`; configurable `base_url`,
  `api_key`, `model`, timeout, retries and cost rates.
- Presets: `deepseek` (worker `deepseek-flash`, thinking `deepseek-v4-pro`),
  `tongyi`, `doubao`, `zhipu`, `ollama`. `config.example.yaml` documents all.
- Thinking toggle: payload `thinking: {"type": "enabled" | "disabled"}`.
- No API key (or `fake=True`) enters **fake mode** with scripted responses or a
  handler, so tests and offline runs need no network.
- `complete_json` extracts fenced/prose JSON, validates, and retries with the
  invalid output + correction prompt. Failures raise `JSONValidationError`.

## 7. Verifier (`services/agent/verifier.py`)

- `Verifier.verify(task, observation, action_result, epoch=...)` calls the LLM in
  thinking mode and validates `{pass, reason, next_action}`.
- `verify_safe` turns epoch cancellation into a skipped result.
- `shadow_verify(...)` spawns a background task (optional callback) for shadow
  acceptance without blocking execution; `drain()` awaits all shadow tasks.
- Checks the `EpochToken` before and after the LLM call and raises
  `EpochCancelled` for stale work.

## 8. Orchestrator (`services/agent/orchestrator.py`)

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> observing
    observing --> planning
    planning --> executing
    planning --> done: planner done / no actions
    executing --> verifying
    verifying --> done: pass
    verifying --> observing: fail + next_action
    observing --> paused: budget exceeded
    planning --> paused: budget exceeded
    executing --> paused: budget exceeded
    verifying --> paused: budget exceeded
    paused --> observing: resume(budget)
    observing --> idle: cancel
    planning --> idle: cancel
    executing --> idle: cancel
    verifying --> idle: cancel
    done --> [*]
```

- Callbacks `observer(task, token)`, `planner(task, obs, history, token)`,
  `executor(actions, token)` may be sync or async and are replaceable.
- **Cancellation**: `EpochManager` tracks `run_id + epoch`. `cancel(run_id,
  epoch)` rejects stale epochs, cancels the active task and bumps the epoch so
  late worker/verifier results are discarded. Cancelled runs emit
  `run_cancelled` and return to `idle`.
- **Budget ledger**: `Budget(max_steps, max_tokens, max_cost_usd)` and
  `BudgetLedger.charge(...)`; exceeding any limit emits `budget_exceeded` and
  moves to `paused`. `resume(budget=..., max_steps=...)` raises limits while
  keeping used totals.
- **Event log**: every transition and action is appended as JSONL
  (`event_id, run_id, epoch, type, timestamp_ms, payload`) matching
  `event.schema.json`.

## 9. Scheduling and safety boundaries

- **Execution isolation**: virtual cursors only produce schedules and motion
  points; the real executor (CGEvent/AX bridge) is an injected adapter. AX and
  CG lanes are separate so accessibility actions never block raw input and raw
  input is never interleaved.
- **Conflict safety**: overlapping bboxes and same-window actions are serialized;
  region claims prevent two cursors from racing on the same UI area.
- **Human takeover**: `CursorManager.set_user_takeover(True)` pauses every
  cursor; `Observation.user_takeover` propagates the state to the planner.
- **Sensitive actions**: codebook opcodes `confirm/cancel` and
  `confirm.schema.json` define the native confirmation contract; actions marked
  `confirm_required` must not be executed until approved.
- **Cancellation boundary**: epoch checks happen before/after observation,
  planning, execution and verification; worker results from an old epoch are
  never committed.
- **Cost control**: token/cost accounting flows from LLM usage into the budget
  ledger; exceeding limits pauses rather than silently continuing.
- **Offline safety**: without an API key, `LLMClient` stays in fake mode and
  never makes network calls.

## Testing

```bash
uv sync
uv run pytest
```

Tests cover diff, crop, codebook round-trip and schemas, motion, cursor
conflicts/rate limiting/takeover, worker pool concurrency/timeout/dedupe/JSON
retry, verifier thinking/shadow/epoch, and orchestrator cancel/budget/JSONL log.
