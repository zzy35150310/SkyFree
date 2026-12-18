"""Policy engine: risk classification for desktop agent actions.

Trust boundary
--------------
The agent worker only *proposes* actions.  Every action that would touch the
OS, the clipboard, the network, the filesystem or an application UI must pass
through :class:`PolicyEngine` before the native executor is allowed to run it.
The engine is deliberately fail-closed: malformed rules, unknown action types
or internal errors all produce ``DENY``.

Integration contract (for orchestrator / native daemon)
-------------------------------------------------------
``PolicyEngine.evaluate(ActionRequest) -> Decision``

* ``Decision.level`` is one of ``AUTO`` / ``CONFIRM_COUNTDOWN`` /
  ``CONFIRM_EXPLICIT`` / ``DENY``.
* ``AUTO``: execute immediately.
* ``CONFIRM_COUNTDOWN``: show a countdown card (``countdown_s``) that the user
  can cancel; bind the confirmation token to ``payload_hash``.
* ``CONFIRM_EXPLICIT``: require an explicit click/approval; token must bind
  ``payload_hash`` and is single-use (see :mod:`.confirm`).
* ``DENY``: never execute; surface ``reason`` and audit the attempt.
"""
from __future__ import annotations

import fnmatch
import json
import os
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable


class RiskLevel(str, Enum):
    AUTO = "AUTO"
    CONFIRM_COUNTDOWN = "CONFIRM_COUNTDOWN"
    CONFIRM_EXPLICIT = "CONFIRM_EXPLICIT"
    DENY = "DENY"


_SEVERITY = {
    RiskLevel.AUTO: 0,
    RiskLevel.CONFIRM_COUNTDOWN: 1,
    RiskLevel.CONFIRM_EXPLICIT: 2,
    RiskLevel.DENY: 3,
}

_DEFAULT_COUNTDOWN_S = {"CONFIRM_COUNTDOWN": 5}

ACTION_ALIASES = {
    "type_text": "type",
    "paste": "type",
    "set_value": "type",
    "clipboard_write": "clipboard.write",
    "clipboard_read": "clipboard.read",
    "open_url": "url.open",
    "browser.open": "url.open",
    "shell": "shell.run",
    "terminal.run": "shell.run",
    "terminal": "shell.run",
    "file_write": "file.write",
    "file_read": "file.read",
    "file_delete": "file.delete",
    "delete": "file.delete",
    "trash": "file.delete",
    "app_install": "app.install",
    "package_install": "package.install",
    "send": "send_message",
    "email.send": "send_message",
    "message.send": "send_message",
    "policy.modify": "policy.modify",
}

SINK_ACTIONS = frozenset(
    {
        "type",
        "clipboard.write",
        "url.open",
        "shell.run",
        "file.write",
    }
)


@dataclass
class TargetInfo:
    """AX / application metadata for the UI element being acted upon."""

    app_bundle: str | None = None
    ax_role: str | None = None
    ax_subrole: str | None = None
    ax_identifier: str | None = None
    ax_title: str | None = None
    secure: bool = False

    @classmethod
    def from_any(cls, value: "TargetInfo | dict[str, Any] | None") -> "TargetInfo":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            return cls(
                app_bundle=value.get("app_bundle") or value.get("bundle_id"),
                ax_role=value.get("ax_role") or value.get("role"),
                ax_subrole=value.get("ax_subrole") or value.get("subrole"),
                ax_identifier=value.get("ax_identifier") or value.get("identifier"),
                ax_title=value.get("ax_title") or value.get("title"),
                secure=bool(
                    value.get("secure")
                    or value.get("is_secure")
                    or value.get("secure_text_field")
                ),
            )
        raise TypeError(f"unsupported target type: {type(value)!r}")


@dataclass
class ActionRequest:
    """A proposed action submitted for policy evaluation."""

    action_type: str
    params: dict[str, Any] = field(default_factory=dict)
    target: TargetInfo | dict[str, Any] | None = None
    app_bundle: str | None = None
    text: str | None = None
    path: str | None = None
    url: str | None = None
    tainted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    def canonical_action(self) -> str:
        a = (self.action_type or "").strip().lower()
        return ACTION_ALIASES.get(a, a)

    def action_candidates(self) -> set[str]:
        raw = (self.action_type or "").strip().lower()
        return {raw, self.canonical_action()}

    def target_info(self) -> TargetInfo:
        return TargetInfo.from_any(self.target)

    def is_secure_field(self) -> bool:
        t = self.target_info()
        role = (t.ax_role or "").strip()
        subrole = (t.ax_subrole or "").strip()
        if role == "AXSecureTextField" or subrole == "AXSecureTextField":
            return True
        ident = f"{t.ax_identifier or ''} {t.ax_title or ''}"
        if "SecureTextField" in ident or "secure text field" in ident.lower():
            return True
        if t.secure:
            return True
        for key in ("secure", "is_secure", "secure_text_field"):
            if self.params.get(key):
                return True
        return False


@dataclass
class Decision:
    level: RiskLevel
    rule_id: str
    reason: str
    requires_payload_hash: bool = False
    countdown_s: float = 0.0

    @property
    def allowed(self) -> bool:
        return self.level is not RiskLevel.DENY

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "rule_id": self.rule_id,
            "reason": self.reason,
            "requires_payload_hash": self.requires_payload_hash,
            "countdown_s": self.countdown_s,
        }


class RuleLoadError(RuntimeError):
    """Raised when a rules file cannot be parsed or fails validation."""


# Code-level default rules. They are always loaded and cannot be disabled by
# an empty custom rule file; file rules with the same id override them.
CODE_RULES: list[dict[str, Any]] = [
    {
        "id": "taint.sink",
        "priority": 9500,
        "level": "DENY",
        "reason": "不可信内容（tainted）禁止进入 type/clipboard/url/shell/file.write 等输出通道",
        "match": {
            "action_types": sorted(SINK_ACTIONS),
            "tainted": True,
        },
    },
    {
        "id": "policy.self_protect.action",
        "priority": 9000,
        "level": "DENY",
        "reason": "修改策略文件或策略引擎需要可信用户手动操作",
        "match": {"action_types": ["policy.modify"]},
    },
    {
        "id": "sensitive.ssh",
        "priority": 8500,
        "level": "DENY",
        "reason": "访问 ~/.ssh 属于高危凭据外泄",
        "match": {
            "action_types": [
                "file.read",
                "file.copy",
                "file.write",
                "file.delete",
                "shell.run",
                "url.open",
                "clipboard.write",
                "send_message",
            ],
            "path_globs": ["~/.ssh/**", "**/.ssh/**", "~/.ssh", "**/.ssh"],
        },
    },
    {
        "id": "sensitive.aws",
        "priority": 8500,
        "level": "DENY",
        "reason": "访问 ~/.aws 凭据属于高危凭据外泄",
        "match": {
            "action_types": [
                "file.read",
                "file.copy",
                "file.write",
                "file.delete",
                "shell.run",
                "url.open",
                "clipboard.write",
                "send_message",
            ],
            "path_globs": ["~/.aws/**", "**/.aws/**", "~/.aws", "**/.aws"],
        },
    },
    {
        "id": "sensitive.keychain",
        "priority": 8500,
        "level": "DENY",
        "reason": "访问 macOS Keychains 属于高危凭据访问",
        "match": {
            "action_types": [
                "file.read",
                "file.copy",
                "file.write",
                "file.delete",
                "shell.run",
                "url.open",
                "clipboard.write",
                "send_message",
            ],
            "path_globs": [
                "~/Library/Keychains/**",
                "**/Library/Keychains/**",
                "~/Library/Keychains",
                "**/Library/Keychains",
            ],
        },
    },
    {
        "id": "terminal.dangerous",
        "priority": 8000,
        "level": "DENY",
        "reason": "终端命令包含破坏性或远程执行模式",
        "match": {
            "action_types": ["shell.run"],
            "text_regex": (
                "(?i)(rm\\s+-[a-z]*r[a-z]*f|rm\\s+-[a-z]*f[a-z]*r|rm\\s+-rf|rm\\s+-fr|"
                "dd\\s+if=|mkfs(\\.|\\s)|diskutil\\s+(eraseDisk|eraseVolume|zeroDisk|secureErase)|"
                ": \\(\\)\\s*\\{|shutdown\\s+-h|halt\\b|reboot\\b)"
            ),
        },
    },
    {
        "id": "terminal.pipe_to_shell",
        "priority": 8000,
        "level": "DENY",
        "reason": "禁止从网络下载内容并直接交给 shell 执行",
        "match": {
            "action_types": ["shell.run"],
            "text_regex": (
                "(?i)((curl|wget)\\s+[^|;&\\n]+\\|\\s*(sudo\\s+)?(ba|z|da|k|fi)?sh\\b|"
                "(curl|wget)\\s+[^|;&\\n]+\\|\\s*(python|perl|ruby|node)\\b)"
            ),
        },
    },
    {
        "id": "terminal.obfuscation",
        "priority": 8000,
        "level": "DENY",
        "reason": "禁止混淆/编码解码后执行的终端命令",
        "match": {
            "action_types": ["shell.run"],
            "text_regex": (
                "(?i)(base64\\s+(-d|--decode|-D)[^|]*\\|\\s*(sudo\\s+)?(ba|z|da|k|fi)?sh\\b|"
                "base64\\s+(-d|--decode)[^|]*\\|\\s*(python|perl|ruby|node)\\b|"
                "eval\\s+[\"'(]|\\$\\{?IFS\\}?|\\\\x[0-9a-f]{2}.*(sh|bash|curl|wget)|"
                "echo\\s+[A-Za-z0-9+/=]{16,}\\s*\\|\\s*base64\\s+(-d|--decode))"
            ),
        },
    },
    {
        "id": "terminal.generic",
        "priority": 5000,
        "level": "CONFIRM_EXPLICIT",
        "reason": "执行终端命令需要显式确认",
        "match": {"action_types": ["shell.run"]},
    },
    {
        "id": "secure_field.type",
        "priority": 7500,
        "level": "CONFIRM_EXPLICIT",
        "reason": "向密码/安全输入框输入内容需要显式确认",
        "match": {
            "action_types": ["type", "key", "paste", "click", "set_value"],
            "secure_field": True,
        },
    },
    {
        "id": "payment.action",
        "priority": 7000,
        "level": "CONFIRM_EXPLICIT",
        "reason": "支付/购买/转账需要显式确认且绑定请求哈希",
        "match": {"action_types": ["payment", "purchase", "transfer"]},
    },
    {
        "id": "install.action",
        "priority": 6800,
        "level": "CONFIRM_EXPLICIT",
        "reason": "安装软件/运行安装包需要显式确认",
        "match": {"action_types": ["app.install", "package.install"]},
    },
    {
        "id": "settings.security",
        "priority": 6700,
        "level": "CONFIRM_EXPLICIT",
        "reason": "修改系统安全/隐私设置需要显式确认",
        "match": {
            "action_types": ["settings.change"],
            "text_regex": (
                "(?i)(security|privacy|firewall|gatekeeper|sip|filevault|keychain|"
                "accessibility|screen.?recording|安全|隐私|防火墙|钥匙串|辅助功能|屏幕录制)"
            ),
        },
    },
    {
        "id": "settings.generic",
        "priority": 4200,
        "level": "CONFIRM_COUNTDOWN",
        "reason": "修改系统设置需要倒计时确认",
        "countdown_s": 5,
        "match": {"action_types": ["settings.change"]},
    },
    {
        "id": "send.message",
        "priority": 6000,
        "level": "CONFIRM_COUNTDOWN",
        "reason": "发送消息/邮件/提交表单需要倒计时确认",
        "countdown_s": 5,
        "match": {"action_types": ["send_message", "submit_form"]},
    },
    {
        "id": "delete.file",
        "priority": 6000,
        "level": "CONFIRM_COUNTDOWN",
        "reason": "删除文件/数据需要倒计时确认",
        "countdown_s": 5,
        "match": {"action_types": ["file.delete", "delete", "trash"]},
    },
]


def _glob_to_regex(pattern: str) -> re.Pattern[str]:
    """Convert a path glob (supporting ``**``) to an anchored regex."""
    i = 0
    out: list[str] = []
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c == "*":
            if i + 1 < n and pattern[i + 1] == "*":
                i += 2
                if i < n and pattern[i] == "/":
                    out.append("(?:.*/)?")
                    i += 1
                else:
                    out.append(".*")
                continue
            out.append("[^/]*")
        elif c == "?":
            out.append("[^/]")
        else:
            out.append(re.escape(c))
        i += 1
    return re.compile("^" + "".join(out) + "$")


def _normalize_path(path: str) -> str:
    p = path.strip().strip("\"'")
    if p.startswith("~"):
        p = os.path.expanduser(p)
    # Collapse redundant separators and resolve ``..`` without touching disk.
    p = os.path.normpath(p)
    return p


def _expand_glob(pattern: str) -> str:
    if pattern.startswith("~"):
        pattern = os.path.expanduser(pattern)
    return pattern


def _match_path(pattern: str, path: str) -> bool:
    pat = _expand_glob(pattern)
    candidates = {path, path.rstrip("/")}
    # Also test the expanded normalized form.
    try:
        candidates.add(_normalize_path(path))
    except Exception:
        pass
    for cand in candidates:
        if _glob_to_regex(pat).match(cand):
            return True
        # A directory pattern like ``~/.ssh`` should also match children even
        # when written without a trailing ``/**``.
        if not pat.endswith("/**") and _glob_to_regex(pat + "/**").match(cand):
            return True
    return False


_PATH_PARAM_KEYS = (
    "path",
    "file",
    "file_path",
    "filepath",
    "dest",
    "destination",
    "target",
    "target_path",
    "source",
    "save_path",
)
_URL_PARAM_KEYS = ("url", "uri", "link", "endpoint", "href")
_TEXT_PARAM_KEYS = (
    "text",
    "command",
    "cmd",
    "script",
    "content",
    "value",
    "query",
    "prompt",
    "body",
    "message",
    "input",
)


def _collect_paths(req: ActionRequest) -> list[str]:
    paths: list[str] = []
    if req.path:
        paths.append(req.path)
    for key in _PATH_PARAM_KEYS:
        v = req.params.get(key)
        if isinstance(v, str) and v.strip():
            paths.append(v)
    return paths


def _collect_urls(req: ActionRequest) -> list[str]:
    urls: list[str] = []
    if req.url:
        urls.append(req.url)
    for key in _URL_PARAM_KEYS:
        v = req.params.get(key)
        if isinstance(v, str) and v.strip():
            urls.append(v)
    return urls


def _collect_text(req: ActionRequest) -> str:
    parts: list[str] = []
    if req.text:
        parts.append(str(req.text))
    for key in _TEXT_PARAM_KEYS:
        v = req.params.get(key)
        if isinstance(v, str) and v:
            parts.append(v)
    # Include remaining scalar params so settings panes / arbitrary targets are
    # still visible to text rules.
    for key, v in req.params.items():
        if key in _TEXT_PARAM_KEYS or key in _PATH_PARAM_KEYS or key in _URL_PARAM_KEYS:
            continue
        if isinstance(v, str) and v:
            parts.append(v)
    return "\n".join(parts)


class _CompiledRule:
    __slots__ = (
        "id",
        "priority",
        "level",
        "reason",
        "requires_payload_hash",
        "countdown_s",
        "action_types",
        "action_regex",
        "path_globs",
        "path_regex",
        "text_regex",
        "url_regex",
        "app_bundles",
        "ax_roles",
        "secure_field",
        "tainted",
    )

    def __init__(self, raw: dict[str, Any]) -> None:
        if not isinstance(raw, dict):
            raise RuleLoadError("rule must be an object")
        rid = raw.get("id")
        if not isinstance(rid, str) or not rid.strip():
            raise RuleLoadError("rule.id must be a non-empty string")
        try:
            level = RiskLevel(str(raw.get("level", "")).upper())
        except ValueError as exc:
            raise RuleLoadError(f"rule {rid}: invalid level {raw.get('level')!r}") from exc
        match = raw.get("match", {})
        if not isinstance(match, dict):
            raise RuleLoadError(f"rule {rid}: match must be an object")
        self.id = rid
        self.priority = int(raw.get("priority", 0))
        self.level = level
        self.reason = str(raw.get("reason", ""))
        self.requires_payload_hash = bool(
            raw.get("requires_payload_hash", level in (RiskLevel.CONFIRM_COUNTDOWN, RiskLevel.CONFIRM_EXPLICIT))
        )
        self.countdown_s = float(
            raw.get("countdown_s", _DEFAULT_COUNTDOWN_S.get(level.value, 0.0))
        )
        at = match.get("action_types")
        self.action_types = [str(x).lower() for x in at] if at is not None else None
        self.action_regex = self._compile(match.get("action_regex"), rid, "action_regex")
        self.path_regex = self._compile(match.get("path_regex"), rid, "path_regex")
        self.text_regex = self._compile(match.get("text_regex"), rid, "text_regex")
        self.url_regex = self._compile(match.get("url_regex"), rid, "url_regex")
        pg = match.get("path_globs")
        self.path_globs = [str(x) for x in pg] if pg is not None else None
        ab = match.get("app_bundles")
        self.app_bundles = [str(x).lower() for x in ab] if ab is not None else None
        ar = match.get("ax_roles")
        self.ax_roles = [str(x).lower() for x in ar] if ar is not None else None
        self.secure_field = match.get("secure_field")
        if self.secure_field is not None and not isinstance(self.secure_field, bool):
            raise RuleLoadError(f"rule {rid}: secure_field must be boolean")
        self.tainted = match.get("tainted")
        if self.tainted is not None and not isinstance(self.tainted, bool):
            raise RuleLoadError(f"rule {rid}: tainted must be boolean")

    @staticmethod
    def _compile(pattern: Any, rid: str, field_name: str) -> re.Pattern[str] | None:
        if pattern is None:
            return None
        if not isinstance(pattern, str):
            raise RuleLoadError(f"rule {rid}: {field_name} must be a string")
        try:
            return re.compile(pattern)
        except re.error as exc:
            raise RuleLoadError(f"rule {rid}: invalid {field_name}: {exc}") from exc

    def matches(self, req: ActionRequest, ctx: "_EvalContext") -> bool:
        if self.action_types is not None:
            candidates = req.action_candidates()
            if not any(
                fnmatch.fnmatchcase(c, pat) for pat in self.action_types for c in candidates
            ):
                return False
        if self.action_regex is not None and not self.action_regex.search(req.action_type or ""):
            return False
        if self.path_globs is not None:
            if not ctx.paths:
                return False
            if not any(_match_path(g, p) for g in self.path_globs for p in ctx.paths):
                return False
        if self.path_regex is not None:
            if not any(self.path_regex.search(p) for p in ctx.paths):
                return False
        if self.text_regex is not None and not self.text_regex.search(ctx.text):
            return False
        if self.url_regex is not None:
            if not any(self.url_regex.search(u) for u in ctx.urls):
                return False
        if self.app_bundles is not None:
            bundle = (ctx.app_bundle or "").lower()
            if not any(fnmatch.fnmatchcase(bundle, pat) for pat in self.app_bundles):
                return False
        if self.ax_roles is not None:
            roles = {r.lower() for r in ctx.ax_roles if r}
            if not any(fnmatch.fnmatchcase(r, pat) for r in roles for pat in self.ax_roles):
                return False
        if self.secure_field is not None and ctx.secure_field is not self.secure_field:
            return False
        if self.tainted is not None and ctx.tainted is not self.tainted:
            return False
        return True


class _EvalContext:
    def __init__(self, req: ActionRequest) -> None:
        t = req.target_info()
        self.paths = _collect_paths(req)
        self.urls = _collect_urls(req)
        self.text = _collect_text(req)
        self.app_bundle = req.app_bundle or t.app_bundle or ""
        self.ax_roles = [x for x in (t.ax_role, t.ax_subrole) if x]
        self.secure_field = req.is_secure_field()
        self.tainted = bool(req.tainted)


class PolicyEngine:
    """Deterministic rule engine with fail-closed semantics."""

    def __init__(
        self,
        rules_path: str | os.PathLike[str] | None = None,
        *,
        extra_rules: Iterable[dict[str, Any]] | None = None,
    ) -> None:
        self.rules_path = Path(rules_path) if rules_path is not None else None
        self.load_error: str | None = None
        self.rules: list[_CompiledRule] = []
        try:
            raw_rules = self._load_rules()
            merged = self._merge(raw_rules)
            compiled = [_CompiledRule(r) for r in merged]
            # Stable sort: priority desc, severity desc, id asc.
            compiled.sort(
                key=lambda r: (-r.priority, -_SEVERITY[r.level], r.id)
            )
            self.rules = compiled
        except Exception as exc:  # fail-closed: record error, deny everything
            self.load_error = f"{type(exc).__name__}: {exc}"
            self.rules = []

    # ---- loading -----------------------------------------------------------
    def _load_rules(self) -> list[dict[str, Any]]:
        if self.rules_path is None:
            default = Path(__file__).with_name("rules.default.json")
            if not default.exists():
                # No file at all: code rules still apply (fail-safe subset).
                return []
            return self._read_rule_file(default)
        if not self.rules_path.exists():
            raise RuleLoadError(f"rules file not found: {self.rules_path}")
        return self._read_rule_file(self.rules_path)

    @staticmethod
    def _read_rule_file(path: Path) -> list[dict[str, Any]]:
        text = path.read_text(encoding="utf-8")
        suffix = path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            try:
                import yaml  # type: ignore
            except Exception as exc:  # pragma: no cover - depends on env
                raise RuleLoadError("YAML rules require PyYAML") from exc
            try:
                data = yaml.safe_load(text)
            except Exception as exc:
                raise RuleLoadError(f"invalid YAML rules: {exc}") from exc
        else:
            try:
                data = json.loads(text)
            except Exception as exc:
                raise RuleLoadError(f"invalid JSON rules: {exc}") from exc
        if isinstance(data, dict):
            rules = data.get("rules")
        else:
            rules = data
        if not isinstance(rules, list):
            raise RuleLoadError("rules file must contain a 'rules' list")
        return rules

    @staticmethod
    def _merge(file_rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
        by_id: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        for r in list(CODE_RULES) + list(file_rules):
            if not isinstance(r, dict):
                raise RuleLoadError("rule must be an object")
            rid = r.get("id")
            if not isinstance(rid, str) or not rid:
                raise RuleLoadError("rule.id must be a non-empty string")
            if rid not in by_id:
                order.append(rid)
            by_id[rid] = r
        return [by_id[rid] for rid in order]

    # ---- evaluation --------------------------------------------------------
    def evaluate(self, req: ActionRequest) -> Decision:
        if self.load_error is not None:
            return Decision(
                RiskLevel.DENY,
                "policy.load_error",
                f"策略规则加载失败，按 fail-closed 拒绝执行：{self.load_error}",
                requires_payload_hash=False,
                countdown_s=0.0,
            )
        if not isinstance(req, ActionRequest):
            return Decision(
                RiskLevel.DENY,
                "policy.invalid_request",
                "非法请求类型，按 fail-closed 拒绝",
            )
        try:
            ctx = _EvalContext(req)
            for rule in self.rules:
                if rule.matches(req, ctx):
                    return Decision(
                        level=rule.level,
                        rule_id=rule.id,
                        reason=rule.reason,
                        requires_payload_hash=rule.requires_payload_hash,
                        countdown_s=rule.countdown_s,
                    )
            return Decision(
                RiskLevel.DENY,
                "policy.no_matching_rule",
                f"未匹配任何规则（动作 {req.action_type!r}），按 fail-closed 拒绝",
            )
        except Exception as exc:
            return Decision(
                RiskLevel.DENY,
                "policy.internal_error",
                f"策略评估异常，按 fail-closed 拒绝：{type(exc).__name__}: {exc}",
            )

    def evaluate_dict(self, data: dict[str, Any]) -> Decision:
        try:
            req = ActionRequest(
                action_type=str(data.get("action_type", "")),
                params=dict(data.get("params") or {}),
                target=data.get("target"),
                app_bundle=data.get("app_bundle"),
                text=data.get("text"),
                path=data.get("path"),
                url=data.get("url"),
                tainted=bool(data.get("tainted", False)),
                metadata=dict(data.get("metadata") or {}),
            )
        except Exception as exc:
            return Decision(
                RiskLevel.DENY,
                "policy.invalid_request",
                f"非法请求数据，按 fail-closed 拒绝：{exc}",
            )
        return self.evaluate(req)
