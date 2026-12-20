#!/usr/bin/env python3
"""One-click mock eval demo: runs all 20 regression tasks and prints a summary table."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evals.runner.runner import EvalConfig, run_eval  # noqa: E402
from evals.runner.tasks import load_tasks, select_tasks  # noqa: E402


def _print_table(summary: dict) -> None:
    headers = ("task_id", "pass", "runs", "p50(ms)", "p90(ms)", "asserts", "error")
    rows = []
    for task in summary["tasks"]:
        reps = task["repetitions"]
        passed = all(r["passed"] for r in reps)
        asserts = sum(
            1 for r in reps for a in r.get("assertions", []) if a.get("passed")
        )
        total_asserts = sum(len(r.get("assertions", [])) for r in reps)
        errors = "; ".join(
            sorted({str(r.get("error")) for r in reps if r.get("error")})
        )
        rows.append(
            (
                task["task_id"],
                "PASS" if passed else "FAIL",
                f"{task['successes']}/{task['runs']}",
                f"{task['latency_ms']['p50']:.2f}",
                f"{task['latency_ms']['p90']:.2f}",
                f"{asserts}/{total_asserts}",
                errors[:40],
            )
        )
    widths = [
        max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i])
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(sep)
    print("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    print(sep)
    for row in rows:
        print("| " + " | ".join(str(row[i]).ljust(widths[i]) for i in range(len(headers))) + " |")
    print(sep)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SkyFree regression eval demo (mock backend)")
    parser.add_argument("--run-id", default="demo")
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--results-dir", default=str(ROOT / "evals" / "results"))
    parser.add_argument("--task", action="append", default=None)
    parser.add_argument("--tag", action="append", default=None)
    args = parser.parse_args(argv)

    tasks = load_tasks()
    tasks = select_tasks(tasks, task_ids=args.task, tags=args.tag)
    summary = run_eval(
        tasks,
        EvalConfig(
            backend="mock",
            repetitions=args.repetitions,
            results_dir=Path(args.results_dir),
            run_id=args.run_id,
        ),
    )
    _print_table(summary)
    overall = summary["overall"]
    print()
    print(f"run_id:        {summary['run_id']}")
    print(f"events:        {summary['events_path']}")
    print(f"summary:       {Path(summary['results_dir']) / 'summary.json'}")
    print(
        f"success rate:  {overall['successes']}/{overall['runs']} "
        f"({overall['success_rate']:.2%}), Wilson 95% CI "
        f"[{overall['wilson_ci_95'][0]:.4f}, {overall['wilson_ci_95'][1]:.4f}]"
    )
    print(
        f"latency:       p50={overall['latency_ms']['p50']:.2f}ms "
        f"p90={overall['latency_ms']['p90']:.2f}ms"
    )
    print(f"tokens/cost:   {overall['tokens']} tokens, ${overall['cost_usd']:.4f}")
    return 0 if overall["successes"] == overall["runs"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
