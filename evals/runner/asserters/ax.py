"""Accessibility (AX) tree assertions.

Mock mode inspects ``MockEnvironment.ax_elements``. Native macOS mode queries
System Events via JXA (osascript -l JavaScript) on a best-effort basis; tests
can inject ``ctx.ax_query_fn``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from typing import Any

from .base import AssertionContext, AssertionResult, Asserter

_MATCH_KEYS = ("app", "role", "title", "title_contains", "value", "value_contains", "name")


def _element_matches(element: dict[str, Any], query: dict[str, Any]) -> bool:
    for key in _MATCH_KEYS:
        if key not in query:
            continue
        expected = query[key]
        if key == "title_contains":
            if str(expected) not in str(element.get("title", "")):
                return False
        elif key == "value_contains":
            if str(expected) not in str(element.get("value", "")):
                return False
        elif key == "name":
            if str(element.get("name", element.get("title", ""))) != str(expected):
                return False
        else:
            if str(element.get(key, "")) != str(expected):
                return False
    return True


def _query_macos_jxa(query: dict[str, Any], timeout: float) -> list[dict[str, Any]]:
    app = str(query.get("app", ""))
    app_js = json.dumps(app)
    script = f"""
(function() {{
  const appName = {app_js};
  try {{
    const se = Application('System Events');
    let procs;
    if (appName) {{
      const matches = se.processes.whose({{name: appName}})();
      if (!matches.length) return JSON.stringify([]);
      procs = [matches[0]];
    }} else {{
      procs = se.processes.whose({{frontmost: true}})();
    }}
    const out = [];
    for (const proc of procs) {{
      let windows;
      try {{ windows = proc.windows(); }} catch (e) {{ windows = []; }}
      for (const win of windows) {{
        let elems;
        try {{ elems = [win].concat(win.entireContents()); }} catch (e) {{ elems = [win]; }}
        for (const el of elems) {{
          try {{
            out.push({{
              app: appName || String(proc.name()),
              role: String(el.role()),
              title: String(el.title()),
              name: String(el.name()),
              value: String(el.value()),
            }});
          }} catch (e) {{}}
        }}
      }}
    }}
    return JSON.stringify(out);
  }} catch (e) {{
    return JSON.stringify([]);
  }}
}})()
"""
    try:
        proc = subprocess.run(
            ["osascript", "-l", "JavaScript", "-e", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0 or not proc.stdout.strip():
        return []
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return []
    return data if isinstance(data, list) else []


class AXAsserter(Asserter):
    type = "ax"

    def _query(self, query: dict[str, Any], ctx: AssertionContext) -> list[dict[str, Any]]:
        if ctx.ax_query_fn is not None:
            return list(ctx.ax_query_fn(query, ctx.timeout))
        if ctx.mock is not None:
            return list(getattr(ctx.mock, "ax_elements", []))
        if sys.platform == "darwin":
            return _query_macos_jxa(query, ctx.timeout)
        return []

    def check(self, spec: dict[str, Any], ctx: AssertionContext) -> AssertionResult:
        query = spec.get("query")
        if not isinstance(query, dict):
            query = {k: v for k, v in spec.items() if k in _MATCH_KEYS}
        if not query:
            return AssertionResult(self.type, False, "missing AX query fields", spec)
        exists_expected = bool(spec.get("exists", True))
        elements = self._query(query, ctx)
        matches = [el for el in elements if _element_matches(el, query)]
        details = {
            "query": query,
            "matched": len(matches),
            "total_elements": len(elements),
            "sample": matches[:3],
        }
        if exists_expected:
            if not matches:
                return AssertionResult(
                    self.type,
                    False,
                    f"AX element not found for query {query}",
                    spec,
                    details,
                )
            return AssertionResult(
                self.type, True, f"AX element found ({len(matches)} match)", spec, details
            )
        if matches:
            return AssertionResult(
                self.type,
                False,
                f"AX element should not exist for query {query} (found {len(matches)})",
                spec,
                details,
            )
        return AssertionResult(self.type, True, "AX element absent as expected", spec, details)
