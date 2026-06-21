"""Smoke tests for the router. Intentionally not exhaustive."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pytest

from thought_budget_router import (
    BudgetRouter,
    FEATURE_NAMES,
    extract_features,
    generate_workload,
)


def test_features_length_matches_names():
    feats = extract_features("hello world")
    assert len(feats) == len(FEATURE_NAMES)


def test_features_distinguish_short_and_long():
    short = extract_features("hi")
    long = extract_features("explain why this distributed cache evicts entries " * 10)
    assert long[0] > short[0]
    assert long[1] > short[1]


def test_router_round_trip(tmp_path):
    samples = generate_workload(n=200, seed=1)
    prompts = [s.prompt for s in samples]
    budgets = [s.true_budget for s in samples]

    router = BudgetRouter().fit(prompts, budgets)
    assert router.is_fitted

    decision = router.predict("Walk through how to debug a flaky test.")
    assert router.min_budget <= decision.predicted_budget <= router.max_budget

    out = tmp_path / "router.json"
    router.save(out)
    loaded = BudgetRouter.load(out)
    again = loaded.predict("Walk through how to debug a flaky test.")
    assert again.predicted_budget == decision.predicted_budget


def test_unfitted_router_rejects_predict():
    router = BudgetRouter()
    with pytest.raises(RuntimeError):
        router.predict("anything")


def test_invalid_coverage_rejected():
    with pytest.raises(ValueError):
        BudgetRouter(target_coverage=0.49)
    with pytest.raises(ValueError):
        BudgetRouter(target_coverage=1.0)


def test_router_beats_max_baseline_on_total_tokens():
    workload = generate_workload(n=600, seed=7)
    split = int(len(workload) * 0.8)
    train, test = workload[:split], workload[split:]

    router = BudgetRouter().fit([s.prompt for s in train], [s.true_budget for s in train])
    routed = sum(d.predicted_budget for d in router.predict_batch([s.prompt for s in test]))
    naive = router.max_budget * len(test)
    assert routed < naive
