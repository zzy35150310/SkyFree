# 屏幕标注 / 教学叠加层（Overlay）

类似 Skydive 的"教你做"能力：在屏幕上绘制矩形框、箭头、文本标签和圆点，几秒后自动消失或按命令清除。用于演示操作步骤、配合语音/文字讲解。

## 1. 设计

| 组件 | 文件 | 职责 |
|---|---|---|
| 原生渲染 | `native/Sources/ThunderCore/Overlay.swift` | `OverlayManager`（主线程 UI）+ `OverlayAnnotation` 解析/编码 + 几何/颜色工具 |
| Daemon 路由 | `native/Sources/ThunderCore/Daemon.swift` | `overlay_show` / `overlay_clear` 请求处理，`DispatchQueue.main.sync` 切到主线程 |
| Python 客户端 | `services/agent/overlay.py` | `OverlayClient` 与标注构造/校验函数 |
| 示例 | `scripts/overlay_demo.py` | 画框 + 箭头 + 文字，3 秒自动消失 |

### 窗口特性

- 每个 `NSScreen` 创建一个无边框 `NSPanel`，`frame` 等于该屏幕的全局 frame（支持多屏；也支持按 annotation 的 `screen` 索引只画在指定屏幕）。
- `ignoresMouseEvents = true`：鼠标事件完全穿透，不阻塞用户操作。
- `level = .screenSaver`（高于 `.floating`）：盖在普通窗口与全屏应用之上。
- `collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]`：跨 Space、覆盖全屏应用、不进入 Cmd+Tab/窗口循环。
- `styleMask = [.borderless, .nonactivatingPanel]` + `canBecomeKey/Main = false`：不抢焦点。
- 进程激活策略为 `.accessory`（无 Dock 图标）。
- 自动消失通过主线程 `DispatchWorkItem` 实现；再次 `show` 会取消上一次的计时并替换内容。

### 坐标系

标注坐标使用**全局左上原点**，与 `CGEvent` 一致。渲染时按主屏高度翻转到 AppKit 的左下原点，再减去目标屏幕的 `frame.origin`：

```
localX = globalX - screenFrame.minX
localY = (primaryHeight - globalY) - screenFrame.minY
```

该转换由 `OverlayGeometry.appKitPoint` 提供，并有单元测试覆盖（含副屏负坐标）。

### 协议

`overlay_show`：

```json
{
  "id": "r1",
  "type": "overlay_show",
  "params": {
    "duration_ms": 3000,
    "annotations": [
      {"kind": "box", "x": 160, "y": 140, "width": 420, "height": 180, "label": "点击这里"},
      {"kind": "arrow", "from_x": 760, "from_y": 420, "to_x": 580, "to_y": 320},
      {"kind": "label", "x": 160, "y": 100, "text": "第一步：打开设置"},
      {"kind": "dot", "x": 500, "y": 400, "radius": 8, "label": "目标"}
    ]
  }
}
```

返回：`{"ok": true, "result": {"ok": true, "count": 4}}`。

`overlay_clear`：无参数，返回 `{"ok": true, "result": {"ok": true}}`。

字段说明（均支持 snake_case；解析时也接受 `fromX` 等 camelCase 及 `w`/`h` 别名）：

| kind | 必填 | 可选 |
|---|---|---|
| `box` | `x`, `y`, `width`/`w`, `height`/`h`（>0） | `label`, `color`, `font_size`, `line_width`, `screen` |
| `arrow` | `from_x`, `from_y`, `to_x`, `to_y` | `color`, `line_width`, `screen` |
| `label` | `x`, `y`, `text`（非空） | `color`, `font_size`, `screen` |
| `dot` | `x`, `y` | `radius`(>0, 默认 8), `label`, `color`, `line_width`, `screen` |

- `color` 支持 `#RRGGBB` / `#RGB` / `#RRGGBBAA` 或命名色 `red/orange/yellow/green/blue/cyan/magenta/white/black`；默认红色高亮 `#FF453A`。
- `duration_ms` 省略时标注会一直保留直到 `overlay_clear`；`0` 表示立即清除；负数返回 `invalid_request`。
- 绘制风格：框为半透明填充 + 圆角高亮描边；标签为深色半透明圆角底 + 白字；箭头带投影与实心箭头；圆点带半透明光晕与白色描边。

### Python API

```python
from services.agent.overlay import OverlayClient

with OverlayClient() as client:
    items = [
        client.box(160, 140, 420, 180, label="点击这里"),
        client.arrow(760, 420, 580, 320),
        client.label(160, 100, "第一步：打开设置"),
    ]
    client.show_annotations(items, duration_ms=3000)
    # 或立即清除：client.clear()
```

`box / arrow / label / dot` 是构造并校验 annotation dict 的静态方法（不发送请求）；`show_annotations` 统一校验后发送 `overlay_show`；`clear` 发送 `overlay_clear`。参数非法时抛 `OverlayError`（`BackendError` 子类），不会发起 RPC。

## 2. 权限

- **覆盖层本身不需要任何 TCC 权限**：无需辅助功能、无需屏幕录制、无需输入监控；窗口仅绘制，不监听/注入事件。
- 若要把"标注 + 截图"合成教学素材，截图仍走 `capture` RPC，需要**屏幕录制**权限；标注本身不会出现在 ScreenCaptureKit 截图中（除非使用系统级录制），需要合成时可在客户端将标注与截图叠加绘制。
- 不抢焦点、不拦截鼠标，因此不会干扰用户接管（Esc 双击等热键逻辑不受影响）。

## 3. 与 MCP 的集成建议

在 `services/agent/mcp_server.py` / `scripts/mcp_server.py` 中可新增工具：

- `overlay_show`：参数 `annotations`（JSON 数组，schema 同上述协议）、`duration_ms` 可选；内部调用 `OverlayClient.show_annotations`。
- `overlay_clear`：调用 `OverlayClient.clear()`。
- 建议提供高层便捷工具如 `overlay_box / overlay_arrow / overlay_label`，或在 `overlay_show` 的工具描述中给出示例，方便 LLM 直接生成教学标注。
- 工具描述中注明：坐标为全局左上原点（与 `capture` 截图像素坐标一致，多屏时按显示器偏移）；建议搭配 `capture` 先观察界面再标注，并设置 `duration_ms`（如 3000–5000）避免残留。
- 与语音/讲解流水线结合时，可由 orchestrator 在每步动作前调用 `overlay_show`，动作完成后调用 `overlay_clear`。

## 4. 测试

```bash
cd native && swift build && swift test
uv run pytest services/agent/tests/test_overlay.py
uv run python scripts/overlay_demo.py
```

## 虚拟光标（cursor）

用于让用户看到 Agent 正在操作哪里，避免“不知道它在干啥”。

- 标注类型：`kind: "cursor"`（`x`/`y` 全局左上原点，`label` 可选，`color` 可选，默认青色）。
- 样式：豆包模拟鼠标同款——三个圆角的纸飞机箭头，尖端蓝色（`#2480FC`）向尾部渐变为白色（`#F5F8FD`），带柔和蓝色光晕与阴影；`color` 只用于胶囊标签配色。路径由 `DoubaoCursorShape`（`Overlay.swift`）按 256×256 设计稿的 26 个描点用向心 Catmull-Rom 生成，高度 36pt，热点在左上圆角尖端。
- 原地更新：`overlay_cursor`（`id` 默认 `agent`，可同时显示多个光标）。
- 动画：`overlay_cursor_animate`（`id`、`points`、`duration_ms`、`label`、`color`），60Hz 插值移动。
- 清除：`overlay_cursors_clear`。
- 与动作同步：
  - 有坐标的动作移动到 (x, y)；
  - `ax_press` / `ax_set_value` 移动到目标 AX 元素 frame 中心；
  - `type` / `key` / `hotkey` 移动到焦点元素或 AXWindow 中心；
  - `open_app` 在 SkyFree 中先移动到 Dock 对应图标，再打开应用；
  - 动作执行前等待光标动画到达（约 200ms），不会“手没到就先做完”。

## 虚拟光标 vs 真实指针

- 屏幕上看到的蓝白纸飞机光标是**叠加层虚拟光标**（`NSWindow` 透明覆盖层），用于展示 Agent 的意图；执行动作时**不会移动用户的真实鼠标指针**。
- 真正对系统生效的是 `thunder-agentd` 发出的 **CGEvent / AX 命令**：真实点击、键盘输入、AXPress/AXSetValue。
- 点击/拖拽/滚轮不会再把真实指针挪到目标：单击优先走 `AXPress`（`axpress_at_point`，不产生任何鼠标移动）；元素没有 AXPress 时回退为“隐藏系统指针 → 在目标坐标发 CGEvent → 指针若仍停在目标处就还原回原位”（用户自己动过鼠标则不抢回）。滚轮带 `x, y` 时同样隐藏指针临时定位、发滚轮、再还原。
- 用真实鼠标**拖动**虚拟光标：左键按住光标（尖端 12pt 以内）即可把虚拟光标拖到任意位置，松手后落下；下一次动画会从拖动后的实际位置重新生成弧线，不会瞬移回旧起点。
