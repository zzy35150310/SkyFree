# SkyFree QA 问题清单（2026-12-20）

> 角色：Claude（终端侧）负责实测 + 走查 + 提问题；VSCode 侧负责按单修复。
> 证据来源：`logs/general/task-20261219-*.jsonl`（用户昨晚 20:47–23:35 的真实任务）、`apps/macos/Sources/SkyFree/*.swift`、`services/agent/*.py`、`native/Sources/ThunderCore/*.swift`。
> 单元测试 `uv run pytest` 全绿（mock / fake daemon），下列问题都出在「真实集成链路」，单测覆盖不到。

---

## 一句话结论

SkyFree「不能真正操控」不是单一 bug，而是 4 个问题叠在一起：
**① 多身份 TCC 权限碎片化 + 权限弹窗反复盖屏 → 键盘/点击被系统拒；
② OverlayClient 把 `SkyFree` 当 daemon 拉起却不带 `--daemon` → 又开出一个 SkyFree 窗口抢前台、吃掉输入；
③ 规划器 `done=True` 不做任何验收（`verifier=None`）→ 空转一步也报「任务完成」；
④ 没有闲聊/任务分流 + 不把最终结论给用户 → “?”、“你好”这类输入也进桌面执行循环，失败或假成功。**

---

## P0（阻断“真正操控”，先修）

### P0-1 OverlayClient 启动 daemon 时丢参数，会误拉起一个 SkyFree GUI 抢前台

- **代码**：`services/agent/general_runner.py:140` 用 `OverlayClient(binary=path)`；`services/agent/overlay.py:272-283` 里 `OverlayClient` 构造 `NativeClient(binary=path)`，**没有传 `args`**；`services/agent/adapters/native.py:71-80` 直接 `Popen([self.binary, *self.args])`。
- **对比**：`MacOSDaemonClient._start`（`adapters/macos_exec.py:158-160`）专门处理了 `THUNDER_AGENTD_ARGS` 以及「文件名是 SkyFree 就补 `--daemon`」，但 `NativeClient` 没有同样的逻辑。
- **后果**：从 SkyFree.app 启动时 `THUNDER_AGENTD_BIN` = `SkyFree.app/Contents/MacOS/SkyFree`，`OverlayClient` 会执行 `SkyFree`（无 `--daemon`）→ `SkyFreeApp.init` 判断 argv0 不含 `thunder-agentd` 也没有 `--daemon` → **启动第二个 SkyFree GUI 进程**；它不读 stdin，`clear_cursors()` 等 5 秒超时被 `except` 吞掉；随后新 GUI 窗口抢到前台。
- **日志证据**：`task-20261219-233353.jsonl` step 6 post 的前台从 `Google Chrome` 变成 `SkyFree`；step 7 规划器写道：「SkyFree 窗口当前在前台，之前输入的“六七”进了它的输入框」。
- **修复建议**：
  1. `NativeClient` 与 `MacOSDaemonClient` 共用同一套 daemon 启动参数解析（读 `THUNDER_AGENTD_ARGS`，且 `Path(binary).name == "SkyFree"` 时默认 `["--daemon"]`）；
  2. 更彻底：`general_runner` 里 `OverlayClient` 直接复用已经连好的 `MacOSDaemonClient`（`OverlayClient(client=...)` 已支持传入 client，见 `overlay.py:266-273`），不要再 spawn 第二个进程；
  3. 加一条集成测试：`THUNDER_AGENTD_BIN=<名为 SkyFree 的假二进制>` 时断言实际 argv 带 `--daemon`、且只启动一个进程。
- **验收**：任务运行期间系统里只有一个 SkyFree 进程；`ps` 看不到任务中途冒出的新 `SkyFree`；前台不会在未执行 `open_app` 时变成 SkyFree。

### P0-2 规划器说 done 就算完成：`verifier=None` 导致假成功

- **代码**：`general_runner.py:166` `verifier=None`；`real_loop.py:1151` `passed=(verify.passed if verify is not None else status == "done")`；`real_loop.py:1303` `status = "done" if (last_verify is None or last_verify.passed) else "failed"`。
- **日志证据**：
  - `task-20261219-213532.jsonl`：用户输入 `?` → 只执行 `wait 800ms` → `run_done {"status":"done","steps":2,"passed":true}`；App 接着显示「任务完成。」；
  - `task-20261219-233506.jsonl`：用户输入 `六七` → 只点了一下 `(500,770)` + `wait 400` → 规划器说「Chrome 中已在 Google 搜索“六七”…任务已完成」→ passed=true（实际什么都没输入）；
  - 用户原话：「你任务完成了个蛋呢，你们都没下到」。
- **修复建议**：
  1. `general_runner` 传入真实验收器：done 时至少做一次 post-observe + 可判定校验（AX 文本/窗口标题/URL；文件任务查文件存在；下载任务查 `~/Downloads` 新文件；搜索任务查 URL/标签页标题含关键词）；
  2. 无动作、或第 1 步就 done 的，禁止直接判 passed；要求规划器给出「证据」字段（引用当前截图里的具体文本），证据与 AX 摘要对不上 → 判失败并要求继续；
  3. `passed=false` 时 App 不能显示「任务完成。」；
- **验收**：`?`/`六七` 这类输入不再产生 `passed=true`；假 done 会被验收器拦下并继续执行或明确报「未完成」。

### P0-3 权限体系缺口：UI 只看 3 项，动作却要 `post_events`；TCC 身份碎片化、弹窗反复盖屏

- **代码/事实**：
  - daemon 返回 5 项权限（`native/Sources/ThunderCore/Permissions.swift:9-44`：accessibility / screen_recording / microphone / input_monitoring / post_events）；
  - 动作预检要求 `accessibility + post_events`（`adapters/macos_exec.py:59-75`），缺了直接 `permission_denied: missing macOS permission(s): accessibility, post_events`；
  - 但 App 的 `PermissionKind` 只有 3 项（`ThunderAgentCore/Models.swift:28-31`），权限弹层只渲染这 3 项（`SkyFree/MainView.swift:582-625`），`postEvents` / `inputMonitoring` 解析了但**从不显示、也不引导授权** → 用户看到「权限」全绿，点击/输入仍被拒；
  - `Permissions.snapshot(request: true)`（`MainViewModel.swift:118, ensurePermissions` 每次连上都调）会触发 `CGRequestScreenCaptureAccess()` / `AXIsProcessTrustedWithOptions(prompt)`；ad-hoc 签名 + 多二进制（`/Applications/SkyFree.app`、`dist/SkyFree.app`、DMG 挂载副本、`native/.build/*/thunder-agentd`、sidecar 以 `SkyFree --daemon` 独立进程跑）各自一份 TCC 记录 → 每次换路径/重建就重新弹窗；
  - 日志：`task-20261219-204733 / 205708`：`permission_denied: Screen Recording permission is not granted`；`task-20261219-213511 / 213548`：`open_app` 成功但 `key` 报 `missing macOS permission(s): accessibility, post_events`；`task-20261219-233353.jsonl` step 1 pre 前台是 `UserNotificationCenter`（系统权限弹窗盖屏），steps 3/5 规划器两次写到「权限弹窗遮挡」。
- **修复建议**：
  1. `PermissionKind` 扩到 5 项（至少把 `postEvents` 做成可见项，能跳「辅助功能」设置；`inputMonitoring` 按需），权限弹层显示 5 项并明确「键盘/点击需要：辅助功能 + post_events」；
  2. 权限没齐时**任务入口直接拦住**，给出「去授权 → 重启 SkyFree」按钮，不要带着残缺权限跑任务；
  3. 稳定 daemon 身份：固定从 `/Applications/SkyFree.app` 运行并统一用 `SkyFree --daemon`；`ensurePermissions` 只在真正缺失时 request（先 preflight，再决定是否弹），避免每次启动都弹系统框盖住屏幕；
  4. 文档/测试脚本别再把 `native/.build/.../thunder-agentd` 当默认身份（`docs/real-loop.md` 实测路径还写着 `~/code/skyfree/native/...`，与当前仓库 `~/Desktop/code/thunder-agent` 不一致）。
- **验收**：新机器上按提示勾完 5 项后重启，不再重复弹窗；键盘/点击不再报 permission_denied；单看「权限」面板就能知道还缺哪一项。

### P0-4 没有「闲聊 / 任务」分流：聊天问题也被当桌面任务执行

- **代码**：`MainViewModel.swift` `submit()` 直接 `runSidecarTask(text)`（除内置演示任务分支外，所有输入都进 `SERVICES/agent/general_runner` 桌面执行循环）。
- **日志证据**：`task-20261219-205754.jsonl` 用户发「你好，介绍一下你自己」→ 被规划成桌面点击 + 输入文字 + 再点击，最后 `budget_exceeded`（那次 `max_steps=2`）。
- **修复建议**：提交前做轻量意图分类（本地规则 + 一句 LLM 二分类）：纯问答/寒暄/问能力 → 走聊天直接回复（不占桌面动作、不碰键鼠）；只有「操作电脑/打开/搜索/下载/输入/点击」类才进 desktop loop。无法确定时先问一句「要我去电脑上操作，还是直接回答？」。
- **验收**：「你好」「?」「你能做什么」直接得到文字回复，不出现 `[observe]/[action]`，不弹权限框，不动键鼠。

---

## P1（体验/稳定性）

### P1-1 `open_app` 不保证把目标 App 切到前台，键盘输入可能落进 SkyFree 自己

- **代码**：`native/Sources/ThunderCore/Actions.swift:649-670` 只调 `NSWorkspace.openApplication(at:configuration:)`（activates=true，2.5s 超时即返回），没有对已运行 App 的 `NSRunningApplication.activate(options: [.activateAllWindows])`，也不校验前台是否切换成功。
- **日志**：`task-20261219-233353` steps 3–7 反复「点窗口 / Cmd+L / 输入」三轮才成功（8 步任务，前 3 轮输入全部落空）。
- **建议**：`open_app` 先查 `NSRunningApplication.runningApplications(withBundleIdentifier:)` 直接 `activate`；`type/key/click` 前做「前台校验」（AXFocusedApplication 的 bundleId 与计划目标一致才发事件，否则先激活并等待 ≤2s）；SkyFree 自己开始任务时主窗口让出焦点（或最小化）。加观察字段 `front_app` 到 `observe` 事件方便验收。
- **验收**：`open_app` 后第一次 `type` 就进目标 App；连续 5 次随机任务不再出现「输入进了 SkyFree 输入框」。

### P1-2 结果不告诉用户：最终结论埋在 `[plan] reason=`，App 只回一句「任务完成。」

- **代码**：`MainViewModel.swift:460-470`（terminationHandler 仅在 exit 0 时 `append(.assistant, "任务完成。")`）；`general_runner._print_event` 把 `plan.reason` 打成 `[plan] … reason=...` 活动日志；没有任何「最终答复」事件。
- **建议**：`run_done` 里带 `summary`（规划器最终 reason 或验收证据摘要）；sidecar 输出 `[result] …`；App 将其作为助手气泡展示（并附截图缩略图/AX 证据）；失败时展示具体失败原因与下一步建议，而不是只给通用提示。
- **验收**：任务结束后对话区能看到「做了什么 + 结果是什么」，而不是只有「任务完成。」。

### P1-3 预算/错误处理：`max_steps` 不一致、stderr 直出、步骤空转

- 日志 `task-20261219-205754` 的 `run_started.budget.max_steps=2`，与代码 `MainViewModel.swift:430` 的 `--max-steps 12` 不一致（疑似旧版/其他入口），预算耗尽时用户看到的是 `budget_exceeded` 细节丢失；
- `general_runner` 的裸 `error: ...`（stderr）不带 `[error]` 前缀，`friendlySidecarLine` 匹配不到 → 原样英文行刷到 UI；
- 规划器常把「wait」也算一步，`'?'` 任务 2 步预算就用完的案例说明预算口径和失败恢复（重试/回滚）需明确。
- **建议**：统一预算配置来源；所有 stderr 行加 `[error]`/`[notice]` 前缀并走友好文案；到达预算前 1 步给规划器发「收尾提示」。

### P1-4 `friendlySidecarLine` 只识别 `accessibility` 关键词，`post_events` 单缺时提示驴唇不对马嘴

- `MainViewModel.swift:503-517`：缺 `post_events` 的报错会落到泛化的「系统权限不足」；应分别针对 `screen_recording` / `accessibility` / `post_events` / `input_monitoring` 给出具体项与设置链接。

### P1-5 打包版依赖仓库与 `.venv`，与「独立 DMG」定位不符

- `runSidecarTask` 需要 `repoRoot` 下 `services/agent/cli.py` + `.venv/bin/python`（或 `uv`），否则报「未找到仓库目录」；DMG 拷到别的 Mac 上无法工作。`repoRoot` 搜索表里还有 `~/Desktop/code/skyfree`、`~/skyfree` 等（未提交改动 `MainViewModel.swift:540-543`），和当前实际仓库 `~/Desktop/code/thunder-agent` 不一致。建议：把 `services/` + 精简运行时打进 App bundle，或至少把路径统一/写进 README。

---

## P2（建议/小问题）

- **P2-1** `Overlay.swift:704,839` 叠加层用 `.screenSaver` 层级；截屏可能把虚拟光标/标签拍进画面干扰视觉规划器（建议截屏排除 overlay 窗口，或仅在 overlay 事件里单独渲染）。
- **P2-2** `ensurePermissions` 一缺权限就自动打开「系统设置」窗口（`MainViewModel.swift:137-155`），会抢焦点；建议只提示 + 用户点按钮再跳。
- **P2-3** 文档/脚本路径漂移：`docs/real-loop.md` 与 `scripts/real_task_demo.py` 的示例路径是 `~/code/skyfree/...`，仓库实际在 `~/Desktop/code/thunder-agent`；`find_agentd_binary` 回退逻辑可能拿到旧 build。
- **P2-4** 缺少真实链路集成测试：建议新增（不碰真键鼠，用 fake daemon 记录 argv/事件）：① `THUNDER_AGENTD_BIN` 指向名为 `SkyFree` 的桩时，`MacOSDaemonClient` 与 `OverlayClient`/`NativeClient` 都必须带 `--daemon`；② `verifier=None` 时零动作 done 不得 passed；③ 权限缺 `post_events` 时的错误文案映射；④ 非任务文本分流。

---

## 给 VSCode 侧的修复顺序建议

1. **P0-1**（OverlayClient/NativeClient 参数）——1 处小改，立刻止住多开 SkyFree 抢焦点；
2. **P0-2**（verifier + 禁止假 done）与 **P0-4**（闲聊分流）——决定「看起来能不能用」；
3. **P0-3**（权限 5 项展示 + 启动校验 + 统一 daemon 身份）——决定真机权限不再反复卡；
4. **P1-1**（前台校验）→ **P1-2**（结果回传给 App）；
5. 补 P2-4 的 4 条集成测试，防回归。

（本清单由终端侧 Claude 实测+走查产出，未改动任何已有源文件；修复后请把每条的验收结果回贴到 AI 终端桥的 VSCode 收件箱。）
