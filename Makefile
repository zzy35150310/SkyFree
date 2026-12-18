SHELL := /bin/bash

.PHONY: dev test lint native eval package clean

dev:
	bash scripts/setup_dev.sh

test:
	uv run pytest

lint:
	uv run python -m compileall -q runtime services packages
	bash -n scripts/setup_dev.sh scripts/build_dmg.sh scripts/notarize.sh
	@if command -v ruff >/dev/null 2>&1; then ruff check runtime services packages; else echo "ruff 未安装，跳过 Python lint"; fi

native:
	swift build --package-path native

eval:
	cd training && uv run python eval.py $(EVAL_ARGS)

package:
	bash scripts/build_dmg.sh

clean:
	rm -rf dist apps/macos/.build
