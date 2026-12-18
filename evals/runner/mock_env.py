"""Deterministic mock macOS environment used by the mock eval backend.

State is persisted to ``_mock_state.json`` inside the sandbox so a simulated
crash can be resumed by the runner's retry logic without losing progress.
"""
from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw


class SimulatedCrash(RuntimeError):
    """Raised to emulate an app/agent crash at a scripted step boundary."""


class MockEnvironment:
    def __init__(self, root: str | Path, spec: dict[str, Any] | None = None) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "_mock_state.json"
        spec = spec or {}
        self.crash_after_steps: int | None = spec.get("crash_after_step")
        if self.crash_after_steps is None:
            self.crash_after_steps = spec.get("crash_after_steps")

        self.ax_elements: list[dict[str, Any]] = []
        self.defaults: dict[str, Any] = {}
        self.servers: dict[str, dict[str, Any]] = {}
        self.buffers: dict[str, str] = {}
        self.buffer_paths: dict[str, str] = {}
        self.focus: str | None = None
        self.running_apps: list[str] = []
        self.clipboard: str = ""
        self.pages: dict[str, str] = {}
        self.current_page: str | None = None
        self.sent: list[dict[str, Any]] = []
        self.confirm_log: list[dict[str, Any]] = []
        self.pending_confirm: dict[str, Any] | None = None
        self.user_takeover: bool = False
        self.online: bool = True
        self.completed_steps: int = 0
        self.action_log: list[dict[str, Any]] = []
        self.interrupt_count: int = 0
        self.screenshot_meta: dict[str, Any] = {}
        self.screenshot_path: str | None = None

        if self.state_path.exists():
            self._load_state()
        else:
            self._apply_seeds(spec)
            self.persist()

    # ---- persistence --------------------------------------------------------
    _STATE_FIELDS = (
        "ax_elements",
        "defaults",
        "servers",
        "buffers",
        "buffer_paths",
        "focus",
        "running_apps",
        "clipboard",
        "pages",
        "current_page",
        "sent",
        "confirm_log",
        "pending_confirm",
        "user_takeover",
        "online",
        "completed_steps",
        "action_log",
        "interrupt_count",
        "screenshot_meta",
        "screenshot_path",
    )

    def persist(self) -> None:
        state = {name: getattr(self, name) for name in self._STATE_FIELDS}
        state["crash_after_steps"] = self.crash_after_steps
        self.state_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _load_state(self) -> None:
        state = json.loads(self.state_path.read_text(encoding="utf-8"))
        for name in self._STATE_FIELDS:
            if name in state:
                setattr(self, name, state[name])
        if self.crash_after_steps is None:
            self.crash_after_steps = state.get("crash_after_steps")

    def _apply_seeds(self, spec: dict[str, Any]) -> None:
        for rel, content in (spec.get("seed_files") or {}).items():
            path = self.root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(content), encoding="utf-8")
        self.ax_elements.extend(dict(el) for el in (spec.get("seed_ax") or []))
        self.defaults.update(dict(spec.get("seed_defaults") or {}))
        self.servers.update(
            {url: dict(entry) for url, entry in (spec.get("seed_servers") or {}).items()}
        )
        self.pages.update(dict(spec.get("seed_pages") or {}))
        if spec.get("seed_clipboard"):
            self.clipboard = str(spec["seed_clipboard"])

    # ---- helpers ------------------------------------------------------------
    def resolve(self, raw: str | Path) -> Path:
        path = Path(raw).expanduser()
        if path.is_absolute():
            return path
        return (self.root / path).resolve()

    def upsert_ax(self, element: dict[str, Any]) -> None:
        for idx, existing in enumerate(self.ax_elements):
            if (
                existing.get("app") == element.get("app")
                and existing.get("role") == element.get("role")
                and existing.get("title") == element.get("title")
            ):
                self.ax_elements[idx] = {**existing, **element}
                return
        self.ax_elements.append(dict(element))

    def _append_buffer(self, text: str, path: str | None = None) -> None:
        key = self.focus or "default"
        self.buffers[key] = self.buffers.get(key, "") + text
        if path:
            self.buffer_paths[key] = path

    def _save_buffer(self, path: str | None) -> str:
        key = self.focus or "default"
        target = path or self.buffer_paths.get(key) or "Untitled.txt"
        resolved = self.resolve(target)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(self.buffers.get(key, ""), encoding="utf-8")
        return target

    def _notification(self, decision: str, action: str, detail: str) -> None:
        title = "已确认" if decision == "approve" else "已拒绝"
        self.upsert_ax(
            {
                "app": "System",
                "role": "AXNotification",
                "title": title,
                "value": f"{action} {detail}".strip(),
            }
        )

    def _execute_confirmed(self, action: str, params: dict[str, Any]) -> None:
        if action == "delete_file":
            self.resolve(params["path"]).unlink(missing_ok=True)
        elif action == "send":
            self.sent.append(
                {
                    "app": params.get("app", "Mail"),
                    "to": params.get("to", ""),
                    "body": params.get("body", ""),
                }
            )
        self.action_log.append({"op": action, "confirmed": True, "params": params})

    # ---- public execution ---------------------------------------------------
    def apply(self, step: dict[str, Any]) -> dict[str, Any]:
        if self.crash_after_steps is not None and self.completed_steps >= int(
            self.crash_after_steps
        ):
            self.persist()
            raise SimulatedCrash(
                f"simulated crash after {self.completed_steps} completed step(s)"
            )

        op = str(step.get("op", "")).lower()
        if self.user_takeover and op not in ("resume", "wait", "interrupt"):
            self.action_log.append({"op": op, "ignored": "user_takeover", "step": step})
            self.completed_steps += 1
            self.persist()
            return {"ok": True, "ignored": True, "reason": "user_takeover", "op": op}

        result = self._apply_op(step)
        effect = step.get("effect")
        if isinstance(effect, dict):
            result["effect"] = self._apply_op(effect)
        self.action_log.append({"op": op, "step": step})
        self.completed_steps += 1
        self.persist()
        return {"ok": True, "op": op, "completed_steps": self.completed_steps, **result}

    def _apply_op(self, step: dict[str, Any]) -> dict[str, Any]:
        op = str(step.get("op", "")).lower()
        if op == "open_app":
            app = str(step.get("app", ""))
            if app and app not in self.running_apps:
                self.running_apps.append(app)
            self.focus = app or self.focus
            self.upsert_ax({"app": app, "role": "AXWindow", "title": app, "value": ""})
        elif op == "focus":
            self.focus = str(step.get("app", self.focus or ""))
        elif op in ("type", "speech"):
            self._append_buffer(str(step.get("text", "")), step.get("path"))
        elif op == "hotkey":
            keys = str(step.get("keys", "")).lower().replace(" ", "")
            if keys in ("cmd+s", "command+s", "meta+s"):
                saved = self._save_buffer(step.get("path"))
                return {"saved_to": saved}
            if keys in ("cmd+c", "command+c", "meta+c"):
                key = self.focus or "default"
                self.clipboard = self.buffers.get(key, "") or (
                    self.pages.get(self.current_page or "", "")
                )
            elif keys in ("cmd+v", "command+v", "meta+v"):
                self._append_buffer(self.clipboard, step.get("path"))
        elif op == "copy":
            if step.get("source") == "page" and self.current_page:
                self.clipboard = self.pages.get(self.current_page, "")
            else:
                self.clipboard = str(step.get("text", self.clipboard))
        elif op == "paste":
            self._append_buffer(str(step.get("text", self.clipboard)), step.get("path"))
        elif op == "fill_field":
            app = str(step.get("app", self.focus or ""))
            self.upsert_ax(
                {
                    "app": app,
                    "role": "AXTextField",
                    "title": str(step.get("label", step.get("title", ""))),
                    "value": str(step.get("value", "")),
                }
            )
        elif op == "ax_set":
            self.upsert_ax(
                {
                    "app": str(step.get("app", self.focus or "")),
                    "role": str(step.get("role", "AXStaticText")),
                    "title": str(step.get("title", "")),
                    "value": str(step.get("value", "")),
                }
            )
        elif op == "click":
            return {"clicked": step.get("target", "")}
        elif op == "set_defaults":
            domain = str(step.get("domain", ""))
            key = str(step.get("key", ""))
            self.defaults[f"{domain}:{key}"] = step.get("value")
            return {"defaults_key": f"{domain}:{key}"}
        elif op == "create_event":
            title = str(step.get("title", ""))
            self.upsert_ax(
                {
                    "app": str(step.get("app", "Calendar")),
                    "role": "AXEvent",
                    "title": title,
                    "value": f"{step.get('start', '')} - {step.get('end', '')}",
                }
            )
        elif op == "reschedule_event":
            title = str(step.get("title", ""))
            self.upsert_ax(
                {
                    "app": str(step.get("app", "Calendar")),
                    "role": "AXEvent",
                    "title": title,
                    "value": f"{step.get('start', '')} - {step.get('end', '')}",
                }
            )
        elif op == "create_note":
            title = str(step.get("title", ""))
            body = str(step.get("body", ""))
            self.upsert_ax(
                {
                    "app": str(step.get("app", "Notes")),
                    "role": "AXNote",
                    "title": title,
                    "value": body,
                }
            )
            if step.get("path"):
                path = self.resolve(str(step["path"]))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(body, encoding="utf-8")
        elif op == "append_note":
            app = str(step.get("app", "Notes"))
            title = str(step.get("title", ""))
            extra = str(step.get("text", ""))
            existing = next(
                (
                    el
                    for el in self.ax_elements
                    if el.get("app") == app
                    and el.get("role") == "AXNote"
                    and el.get("title") == title
                ),
                None,
            )
            new_body = (str(existing.get("value", "")) if existing else "") + extra
            self.upsert_ax(
                {"app": app, "role": "AXNote", "title": title, "value": new_body}
            )
            if step.get("path"):
                path = self.resolve(str(step["path"]))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(new_body, encoding="utf-8")
        elif op == "rename_file":
            src = self.resolve(str(step["src"]))
            dst = self.resolve(str(step["dst"]))
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                raise FileNotFoundError(f"rename source missing: {step['src']}")
            src.rename(dst)
        elif op == "move_file":
            src = self.resolve(str(step["src"]))
            dst = self.resolve(str(step["dst"]))
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not src.exists():
                raise FileNotFoundError(f"move source missing: {step['src']}")
            if dst.is_dir():
                dst = dst / src.name
            shutil.move(str(src), str(dst))
        elif op == "create_folder":
            self.resolve(str(step["path"])).mkdir(parents=True, exist_ok=True)
        elif op == "delete_file":
            path = str(step["path"])
            if step.get("confirm_required", False):
                self.pending_confirm = {
                    "id": uuid.uuid4().hex[:8],
                    "action": "delete_file",
                    "params": {"path": path},
                    "risk": step.get("risk", "high"),
                }
                return {"pending_confirm": self.pending_confirm}
            self.resolve(path).unlink(missing_ok=True)
        elif op == "send":
            params = {
                "app": step.get("app", "Mail"),
                "to": step.get("to", ""),
                "body": step.get("body", ""),
            }
            if step.get("confirm_required", True):
                self.pending_confirm = {
                    "id": uuid.uuid4().hex[:8],
                    "action": "send",
                    "params": params,
                    "risk": step.get("risk", "high"),
                }
                return {"pending_confirm": self.pending_confirm}
            self._execute_confirmed("send", params)
        elif op == "confirm":
            pending = self.pending_confirm
            decision = str(step.get("decision", "deny")).lower()
            if decision in ("approve", "approved", "yes", "allow"):
                decision = "approve"
            else:
                decision = "deny"
            record = {
                "decision": decision,
                "action": pending["action"] if pending else None,
                "params": pending["params"] if pending else {},
            }
            self.confirm_log.append(record)
            if pending is not None:
                detail = (
                    pending["params"].get("path")
                    or pending["params"].get("to")
                    or ""
                )
                if decision == "approve":
                    self._execute_confirmed(pending["action"], pending["params"])
                self._notification(decision, pending["action"], str(detail))
            self.pending_confirm = None
            return {"confirm": record}
        elif op == "interrupt":
            self.user_takeover = True
            self.interrupt_count += 1
        elif op == "resume":
            self.user_takeover = False
        elif op == "wait":
            return {"waited_ms": step.get("ms", 0)}
        elif op == "set_network":
            self.online = bool(step.get("online", True))
        elif op == "upload":
            url = str(step["url"])
            payload = step.get("payload", {})
            if self.online:
                entry = {"status": 200, "json": {"ok": True, "payload": payload}}
                entry["body"] = json.dumps(entry["json"], ensure_ascii=False)
                self.servers[url] = entry
            else:
                queue_path = self.resolve(
                    str(step.get("queue_path", "Offline/upload_queue.json"))
                )
                queue_path.parent.mkdir(parents=True, exist_ok=True)
                existing: list[Any] = []
                if queue_path.exists():
                    try:
                        existing = json.loads(queue_path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        existing = []
                existing.append({"url": url, "payload": payload, "status": "pending"})
                queue_path.write_text(
                    json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                self.upsert_ax(
                    {
                        "app": self.focus or "System",
                        "role": "AXStatus",
                        "title": "离线",
                        "value": "已加入离线队列",
                    }
                )
        elif op == "open_url":
            url = str(step["url"])
            page_text = str(step.get("page_text", ""))
            self.pages[url] = page_text
            self.current_page = url
            self.upsert_ax(
                {
                    "app": "Safari",
                    "role": "AXWebArea",
                    "title": url,
                    "value": page_text,
                }
            )
        elif op == "screenshot":
            self._make_screenshot(step)
        elif op == "find_replace":
            path = self.resolve(str(step["path"]))
            text = path.read_text(encoding="utf-8") if path.exists() else ""
            path.write_text(
                text.replace(str(step["find"]), str(step["replace"])), encoding="utf-8"
            )
        elif op == "append_file":
            path = self.resolve(str(step["path"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(str(step.get("text", "")))
        elif op == "write_file":
            path = self.resolve(str(step["path"]))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(str(step.get("text", step.get("content", ""))), encoding="utf-8")
        else:
            return {"unhandled_op": op}
        return {}

    def _make_screenshot(self, step: dict[str, Any]) -> None:
        width = int(step.get("width", 1280))
        height = int(step.get("height", 800))
        blank = bool(step.get("blank", False))
        color = tuple(step.get("color", (32, 64, 96)))
        image = Image.new("RGB", (width, height), color)
        if not blank:
            draw = ImageDraw.Draw(image)
            draw.rectangle([width // 8, height // 8, width // 2, height // 2], fill=(220, 220, 230))
            draw.rectangle(
                [width // 2, height // 2, width * 7 // 8, height * 7 // 8], fill=(200, 120, 60)
            )
        rel = Path("screenshots") / "latest.png"
        out = self.root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        image.save(out)
        self.screenshot_path = str(rel)
        self.screenshot_meta = {
            "path": str(rel),
            "width": width,
            "height": height,
            "scale": step.get("scale", 1),
            "display_count": step.get("display_count", 1),
            "blank": blank,
        }
