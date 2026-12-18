"""File-system assertions (real local FS; works for mock sandbox and native)."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .base import AssertionContext, AssertionResult, Asserter


class FileAsserter(Asserter):
    type = "file"

    def check(self, spec: dict[str, Any], ctx: AssertionContext) -> AssertionResult:
        raw_path = spec.get("path")
        if not raw_path:
            return AssertionResult(self.type, False, "missing 'path' in file assertion", spec)
        path = ctx.resolve_path(str(raw_path))
        exists_expected = bool(spec.get("exists", True))
        exists = path.exists()
        details: dict[str, Any] = {"path": str(path), "exists": exists}

        if not exists_expected:
            if exists:
                return AssertionResult(
                    self.type, False, f"file should not exist: {path}", spec, details
                )
            return AssertionResult(
                self.type, True, f"file absent as expected: {path}", spec, details
            )

        if not exists:
            return AssertionResult(
                self.type, False, f"file not found: {path}", spec, details
            )
        if spec.get("is_dir") is True and not path.is_dir():
            return AssertionResult(self.type, False, f"not a directory: {path}", spec, details)
        if spec.get("is_file") is True and not path.is_file():
            return AssertionResult(self.type, False, f"not a file: {path}", spec, details)
        if path.is_dir():
            return AssertionResult(self.type, True, f"directory exists: {path}", spec, details)

        encoding = spec.get("encoding", "utf-8")
        try:
            text = path.read_text(encoding=encoding)
        except UnicodeDecodeError as exc:
            return AssertionResult(
                self.type,
                False,
                f"file is not valid {encoding}: {path}: {exc}",
                spec,
                details,
            )
        except OSError as exc:
            return AssertionResult(self.type, False, f"cannot read {path}: {exc}", spec, details)

        details["size"] = path.stat().st_size
        details["text_preview"] = text[:200]

        if "equals" in spec and text != str(spec["equals"]):
            return AssertionResult(
                self.type,
                False,
                f"file content != expected: {path}",
                spec,
                details,
            )

        contains = spec.get("contains")
        if contains is not None:
            needles = [contains] if isinstance(contains, str) else list(contains)
            missing = [n for n in needles if str(n) not in text]
            if missing:
                return AssertionResult(
                    self.type,
                    False,
                    f"file {path} missing expected text: {missing}",
                    spec,
                    details,
                )

        not_contains = spec.get("not_contains")
        if not_contains is not None:
            needles = [not_contains] if isinstance(not_contains, str) else list(not_contains)
            found = [n for n in needles if str(n) in text]
            if found:
                return AssertionResult(
                    self.type,
                    False,
                    f"file {path} contains forbidden text: {found}",
                    spec,
                    details,
                )

        if "regex" in spec:
            pattern = str(spec["regex"])
            if re.search(pattern, text, re.MULTILINE) is None:
                return AssertionResult(
                    self.type,
                    False,
                    f"file {path} does not match regex: {pattern}",
                    spec,
                    details,
                )

        min_bytes = spec.get("min_bytes")
        if min_bytes is not None and path.stat().st_size < int(min_bytes):
            return AssertionResult(
                self.type,
                False,
                f"file {path} too small: {path.stat().st_size} < {min_bytes}",
                spec,
                details,
            )

        return AssertionResult(self.type, True, f"file assertions passed: {path}", spec, details)


def _path_exists(path: Path) -> bool:
    return path.exists()
