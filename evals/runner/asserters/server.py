"""HTTP server assertions (real urllib GET or mock server state)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from .base import AssertionContext, AssertionResult, Asserter


def _json_contains(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        if not isinstance(actual, dict):
            return False
        return all(k in actual and _json_contains(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False
        return all(any(_json_contains(item, exp) for item in actual) for exp in expected)
    return actual == expected


class ServerAsserter(Asserter):
    type = "server"

    def _fetch(self, url: str, ctx: AssertionContext) -> tuple[bool, int | None, str, Any]:
        if ctx.http_getter is not None:
            try:
                status, body = ctx.http_getter(url, ctx.timeout)
                try:
                    parsed = json.loads(body)
                except (json.JSONDecodeError, TypeError):
                    parsed = None
                return True, int(status), body, parsed
            except Exception:  # noqa: BLE001 - unreachable is data
                return False, None, "", None
        if ctx.mock is not None:
            servers = getattr(ctx.mock, "servers", {})
            entry = servers.get(url)
            if entry is None:
                return False, None, "", None
            body = entry.get("body", "")
            parsed = entry.get("json")
            if parsed is None and body:
                try:
                    parsed = json.loads(body)
                except json.JSONDecodeError:
                    parsed = None
            return True, entry.get("status", 200), body, parsed
        request = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=ctx.timeout) as resp:
                status = int(resp.status)
                body = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        except Exception:  # noqa: BLE001 - network failures mean unreachable
            return False, None, "", None
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = None
        return True, status, body, parsed

    def check(self, spec: dict[str, Any], ctx: AssertionContext) -> AssertionResult:
        url = spec.get("url")
        if not url:
            return AssertionResult(self.type, False, "missing 'url' in server assertion", spec)
        reachable_expected = bool(spec.get("reachable", True))
        reachable, status, body, parsed = self._fetch(str(url), ctx)
        details = {"url": url, "reachable": reachable, "status": status}
        if not reachable_expected:
            if reachable:
                return AssertionResult(
                    self.type,
                    False,
                    f"server should be unreachable but responded {status}: {url}",
                    spec,
                    details,
                )
            return AssertionResult(
                self.type, True, f"server unreachable as expected: {url}", spec, details
            )
        if not reachable:
            return AssertionResult(
                self.type, False, f"server unreachable: {url}", spec, details
            )
        if "status" in spec and status != int(spec["status"]):
            return AssertionResult(
                self.type,
                False,
                f"server status {status} != {spec['status']}",
                spec,
                details,
            )
        if "body_contains" in spec:
            needles = spec["body_contains"]
            needles = [needles] if isinstance(needles, str) else list(needles)
            missing = [n for n in needles if str(n) not in body]
            if missing:
                return AssertionResult(
                    self.type,
                    False,
                    f"server body missing {missing}",
                    spec,
                    details,
                )
        if "json_contains" in spec:
            if not _json_contains(parsed, spec["json_contains"]):
                details["json"] = parsed
                return AssertionResult(
                    self.type,
                    False,
                    f"server JSON does not contain {spec['json_contains']}",
                    spec,
                    details,
                )
        return AssertionResult(
            self.type, True, f"server assertion passed: {url} ({status})", spec, details
        )
