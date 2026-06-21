"""End-to-end demo.

Generates a synthetic workload, splits it 80/20, fits the router on the train
half, and reports the total thinking tokens allocated under three policies on
the held-out test half:

  baseline_max:     always request the model's full thinking budget
  baseline_median:  always request the train-set median budget
  router:           use thought-budget-router's per-prompt prediction

We also report coverage (fraction of prompts whose allocated budget >= the
true required budget) and the average over-allocation per prompt.

The chart at the end is saved to docs/before_after.png and is the only chart
referenced in the README.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from thought_budget_router import BudgetRouter, generate_workload  # noqa: E402


def evaluate(name: str, allocated: list[int], true_budgets: list[int]) -> dict:
    total = sum(allocated)
    covered = sum(1 for a, t in zip(allocated, true_budgets) if a >= t)
    over = [max(0, a - t) for a, t in zip(allocated, true_budgets)]
    return {
        "name": name,
        "total_tokens": total,
        "coverage": covered / len(allocated),
        "avg_over_allocation": sum(over) / len(over),
    }


def main() -> int:
    workload = generate_workload(n=1200, seed=42)
    split = int(len(workload) * 0.8)
    train, test = workload[:split], workload[split:]

    train_prompts = [s.prompt for s in train]
    train_budgets = [s.true_budget for s in train]
    test_prompts = [s.prompt for s in test]
    test_budgets = [s.true_budget for s in test]

    router = BudgetRouter(target_coverage=0.95).fit(train_prompts, train_budgets)

    max_budget = router.max_budget
    median_budget = int(median(train_budgets))

    baseline_max = [max_budget] * len(test_budgets)
    baseline_median = [median_budget] * len(test_budgets)
    routed = [d.predicted_budget for d in router.predict_batch(test_prompts)]

    results = [
        evaluate("baseline_max", baseline_max, test_budgets),
        evaluate("baseline_median", baseline_median, test_budgets),
        evaluate("router", routed, test_budgets),
    ]

    print("Test set size:", len(test_budgets))
    print(f"{'policy':<18}{'total_tokens':>14}{'coverage':>12}{'avg_over':>14}")
    for r in results:
        print(
            f"{r['name']:<18}{r['total_tokens']:>14,}"
            f"{r['coverage']:>12.3f}{r['avg_over_allocation']:>14.1f}"
        )

    # Persist numbers for downstream tooling and as evidence the chart is not faked.
    numbers_path = ROOT / "docs" / "results.txt"
    numbers_path.parent.mkdir(parents=True, exist_ok=True)
    with numbers_path.open("w", encoding="utf-8") as fh:
        fh.write(f"Test set size: {len(test_budgets)}\n")
        fh.write(f"Median train budget: {median_budget}\n")
        fh.write(f"Max budget: {max_budget}\n\n")
        fh.write(f"{'policy':<18}{'total_tokens':>14}{'coverage':>12}{'avg_over':>14}\n")
        for r in results:
            fh.write(
                f"{r['name']:<18}{r['total_tokens']:>14,}"
                f"{r['coverage']:>12.3f}{r['avg_over_allocation']:>14.1f}\n"
            )

    _render_chart(results, ROOT / "docs" / "before_after.png")
    return 0


def _render_chart(results: list[dict], out_path: Path) -> None:
    labels = [r["name"] for r in results]
    totals = np.array([r["total_tokens"] for r in results], dtype=float)
    coverage = np.array([r["coverage"] for r in results], dtype=float)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_tokens, ax_cov) = plt.subplots(
        1, 2, figsize=(11, 4.5), gridspec_kw={"wspace": 0.3}
    )

    colors = ["#b0b0b0", "#7a9cc6", "#2a7a3f"]
    bars = ax_tokens.bar(labels, totals / 1000.0, color=colors)
    ax_tokens.set_ylabel("Total thinking tokens allocated (thousands)")
    ax_tokens.set_title("Total thinking tokens on the test set")
    ax_tokens.set_ylim(0, totals.max() / 1000.0 * 1.18)
    for bar, value in zip(bars, totals):
        ax_tokens.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{int(value):,}",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    bars2 = ax_cov.bar(labels, coverage * 100.0, color=colors)
    ax_cov.set_ylabel("Coverage (percent of prompts with enough budget)")
    ax_cov.set_title("Coverage on the test set")
    ax_cov.set_ylim(0, 110)
    for bar, value in zip(bars2, coverage):
        ax_cov.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value * 100:.1f}%",
            ha="center",
            va="bottom",
            fontsize=10,
        )

    fig.suptitle(
        "Thought budget router: tokens allocated and coverage vs naive baselines",
        fontsize=12,
    )
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart written to {out_path}")


if __name__ == "__main__":
    raise SystemExit(main())
