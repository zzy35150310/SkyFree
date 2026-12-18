"""macOS defaults assertions (real `defaults read` or mock dictionary)."""
from __future__ import annotations

import subprocess
import sys
from typing import Any

from .base import AssertionContext, AssertionResult, Asserter, values_equal


class DefaultsAsserter(Asserter):
    type = "defaults"

    def _read(self, domain: str, key: str, ctx: AssertionContext) -> tuple[bool, Any, str]:
        if ctx.defaults_runner is not None:
            code, out, err = ctx.defaults_runner(domain, key, ctx.timeout)
            if code != 0:
                return False, None, err.strip()
            return True, out.strip(), ""
        if ctx.mock is not None:
            defaults = getattr(ctx.mock, "defaults", {})
            composite = f"{domain}:{key}"
            if composite in defaults:
                return True, defaults[composite], ""
            return False, None, "key not found"
        if sys.platform != "darwin":
            return False, None, "defaults is only available on macOS"
        try:
            proc = subprocess.run(
                ["defaults", "read", domain, key],
                capture_output=True,
                text=True,
                timeout=ctx.timeout,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            return False, None, str(exc)
        if proc.returncode != 0:
            return False, None, proc.stderr.strip()
        return True, proc.stdout.strip(), ""

    def check(self, spec: dict[str, Any], ctx: AssertionContext) -> AssertionResult:
        domain = spec.get("domain")
        key = spec.get("key")
        if not domain or not key:
            return AssertionResult(
                self.type, False, "missing 'domain' or 'key' in defaults assertion", spec
            )
        exists_expected = bool(spec.get("exists", True))
        exists, value, err = self._read(str(domain), str(key), ctx)
        details = {"domain": domain, "key": key, "exists": exists, "value": value}
        if not exists_expected:
            if exists:
                return AssertionResult(
                    self.type,
                    False,
                    f"defaults {domain} {key} should not exist (value={value!r})",
                    spec,
                    details,
                )
            return AssertionResult(
                self.type, True, f"defaults {domain} {key} absent as expected", spec, details
            )
        if not exists:
            return AssertionResult(
                self.type,
                False,
                f"defaults {domain} {key} not found: {err}",
                spec,
                details,
            )
        if "equals" in spec and not values_equal(value, spec["equals"]):
            return AssertionResult(
                self.type,
                False,
                f"defaults {domain} {key} = {value!r}, expected {spec['equals']!r}",
                spec,
                details,
            )
        if "not_equals" in spec and values_equal(value, spec["not_equals"]):
            return AssertionResult(
                self.type,
                False,
                f"defaults {domain} {key} should not equal {spec['not_equals']!r}",
                spec,
                details,
            )
        if "contains" in spec and str(spec["contains"]) not in str(value):
            return AssertionResult(
                self.type,
                False,
                f"defaults {domain} {key} = {value!r} missing {spec['contains']!r}",
                spec,
                details,
            )
        if "one_of" in spec:
            options = list(spec["one_of"])
            if not any(values_equal(value, opt) for opt in options):
                return AssertionResult(
                    self.type,
                    False,
                    f"defaults {domain} {key} = {value!r}, not in {options!r}",
                    spec,
                    details,
                )
        return AssertionResult(
            self.type, True, f"defaults {domain} {key} matches ({value!r})", spec, details
        )
