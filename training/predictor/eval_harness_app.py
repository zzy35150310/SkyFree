"""阶段六真实桌面评测用受控 GUI 窗口（Tkinter/Aqua，真实屏幕像素）。

用途：在用户桌面上打开一个独立的测试窗口，按确定性时间线改变颜色/文字/列表/滚动位置，
并在中途弹出/关闭一个 Toplevel 对话框，供 `session_recorder.py` 以真实屏幕录制方式采集
独立 Session。它不是 Finder/Safari/VS Code 等原生应用，报告中必须如实标记为
`app=SkyFreeEvalHarness` 的受控真实窗口场景。

用法：
  .venv/bin/python training/predictor/eval_harness_app.py --duration 18
"""
from __future__ import annotations

import argparse
import time
import tkinter as tk
from tkinter import ttk

MODES = [
    ("Home", "#eef2ff", "#1e3a8a", "SkyFree Predictor real-screen evaluation"),
    ("Files", "#ecfdf5", "#065f46", "Files view — list of test items"),
    ("Search", "#fff7ed", "#9a3412", "Search results — query: antenna"),
    ("Settings", "#fdf2f8", "#9d174d", "Settings — toggles and sections"),
    ("Loading", "#eff6ff", "#1d4ed8", "Loading simulation — please wait"),
    ("Editor", "#f8fafc", "#0f172a", "Editor — unsaved evaluation document"),
]


def _render(root: tk.Tk, frame: tk.Frame, mode_idx: int, tick_no: int) -> None:
    title, bg, fg, heading = MODES[mode_idx % len(MODES)]
    for child in frame.winfo_children():
        child.destroy()
    frame.configure(bg=bg)
    tk.Label(frame, text=heading, font=("Helvetica", 26, "bold"), bg=bg, fg=fg).pack(
        anchor="w", padx=28, pady=(22, 4)
    )
    tk.Label(frame, text=f"{title}  |  tick {tick_no}", font=("Helvetica", 14), bg=bg, fg=fg).pack(
        anchor="w", padx=28, pady=(0, 14)
    )
    body = tk.Frame(frame, bg=bg)
    body.pack(fill="both", expand=True, padx=28, pady=8)
    # 大色块 + 列表，保证状态变化足够明显
    color = "#" + "%02x%02x%02x" % (
        80 + (mode_idx * 29) % 140,
        110 + (tick_no * 17) % 120,
        190 - (mode_idx * 23) % 110,
    )
    panel = tk.Frame(body, bg=color, width=360, height=330)
    panel.pack(side="left", fill="both", expand=True, padx=(0, 18))
    panel.pack_propagate(False)
    tk.Label(
        panel, text=f"MODE {mode_idx % len(MODES)}", font=("Helvetica", 44, "bold"),
        bg=color, fg="white",
    ).pack(expand=True)
    right = tk.Frame(body, bg=bg)
    right.pack(side="left", fill="both", expand=True)
    listbox = tk.Listbox(right, font=("Helvetica", 15), height=9)
    for i in range(14):
        listbox.insert("end", f"Evaluation item {i + 1:02d} — {title}")
    listbox.selection_set((tick_no + mode_idx) % 14)
    listbox.see(max(0, (tick_no * 2) % 10))
    listbox.pack(fill="x")
    pb = ttk.Progressbar(right, mode="determinate", maximum=100)
    pb["value"] = (tick_no * 13) % 100
    pb.pack(fill="x", pady=12)
    tk.Label(
        right, text=f"Progress {(tick_no * 13) % 100}%   items 14", font=("Helvetica", 13),
        bg=bg, fg=fg,
    ).pack(anchor="w")
    tk.Button(right, text="Primary Action", font=("Helvetica", 14, "bold")).pack(
        anchor="w", pady=8
    )


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--duration", type=float, default=18.0)
    p.add_argument("--step", type=float, default=0.55)
    args = p.parse_args()

    root = tk.Tk()
    root.title("SkyFree Predictor Eval Harness")
    root.geometry("1280x800+64+40")
    root.configure(bg="#eef2ff")
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass
    frame = tk.Frame(root, bg="#eef2ff")
    frame.pack(fill="both", expand=True)
    dialog: tk.Toplevel | None = None
    t0 = time.monotonic()
    last_step = -1
    dialog_phase = 0

    def tick() -> None:
        nonlocal dialog, last_step, dialog_phase
        elapsed = time.monotonic() - t0
        if elapsed >= args.duration:
            if dialog is not None:
                dialog.destroy()
            root.destroy()
            return
        step = int(elapsed / args.step)
        if step != last_step:
            last_step = step
            _render(root, frame, step, step)
        # 5.2s ~ 8.2s 显示模态对话框（真实 Toplevel 窗口）
        if 5.2 <= elapsed < 8.2:
            if dialog is None:
                dialog_phase += 1
                dialog = tk.Toplevel(root)
                dialog.title("Confirm action")
                dialog.geometry("460x230+220+220")
                try:
                    dialog.attributes("-topmost", True)
                except tk.TclError:
                    pass
                dialog.configure(bg="#ffffff")
                tk.Label(
                    dialog, text="Apply settings change?", font=("Helvetica", 22, "bold"),
                    bg="#ffffff", fg="#111827",
                ).pack(pady=26)
                tk.Label(
                    dialog, text="This is a controlled evaluation dialog.",
                    font=("Helvetica", 13), bg="#ffffff", fg="#374151",
                ).pack()
                btns = tk.Frame(dialog, bg="#ffffff")
                btns.pack(pady=20)
                tk.Button(btns, text="Cancel", font=("Helvetica", 14), width=12).pack(side="left", padx=8)
                tk.Button(btns, text="Confirm", font=("Helvetica", 14, "bold"), width=12).pack(side="left", padx=8)
        elif dialog is not None:
            dialog.destroy()
            dialog = None
        root.after(50, tick)

    _render(root, frame, 0, 0)
    root.after(50, tick)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())