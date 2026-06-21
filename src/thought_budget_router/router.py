"""Predict the thinking-token budget required for a prompt.

The router is a ridge regression in log space. We fit on (features, log_budget)
pairs, then at inference time we exponentiate, add a safety margin in quantile
space, and clamp to a configured min/max range.

Why ridge and not a tree or a small MLP: latency. A dot product over 11 features
runs in tens of microseconds and adds nothing to p99. Trees and MLPs are
overkill for a problem with this much label noise.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .features import FEATURE_NAMES, extract_features


@dataclass(frozen=True)
class BudgetDecision:
    predicted_budget: int
    raw_log_estimate: float
    residual_quantile: float
    feature_vector: list[float]


class BudgetRouter:
    """Ridge regression on log(budget) with a calibrated upper quantile margin.

    Parameters
    ----------
    min_budget, max_budget:
        Hard clamps applied to every prediction. Defaults match the public
        Claude extended-thinking range at the time of writing.
    target_coverage:
        Fraction of training examples whose true budget must fall under the
        predicted budget. The residual margin is set to that empirical quantile.
    l2:
        Ridge penalty. Tiny by default because we only have 11 features.
    """

    def __init__(
        self,
        min_budget: int = 256,
        max_budget: int = 8192,
        target_coverage: float = 0.95,
        l2: float = 1.0,
    ) -> None:
        if not (0.5 <= target_coverage < 1.0):
            raise ValueError("target_coverage must be in [0.5, 1.0)")
        if min_budget <= 0 or max_budget <= min_budget:
            raise ValueError("budget bounds invalid")
        self.min_budget = min_budget
        self.max_budget = max_budget
        self.target_coverage = target_coverage
        self.l2 = l2
        self._weights: np.ndarray | None = None
        self._margin: float = 0.0
        self._feature_names = list(FEATURE_NAMES)

    @property
    def is_fitted(self) -> bool:
        return self._weights is not None

    def fit(self, prompts: Sequence[str], budgets: Sequence[int]) -> "BudgetRouter":
        if len(prompts) != len(budgets):
            raise ValueError("prompts and budgets length mismatch")
        if len(prompts) < len(self._feature_names):
            raise ValueError("need at least one example per feature")

        X = np.array([extract_features(p) for p in prompts], dtype=np.float64)
        y = np.log(np.asarray(budgets, dtype=np.float64))

        n_features = X.shape[1]
        reg = self.l2 * np.eye(n_features)
        # Do not regularize the bias term (last column).
        reg[-1, -1] = 0.0
        self._weights = np.linalg.solve(X.T @ X + reg, X.T @ y)

        predictions = X @ self._weights
        residuals = y - predictions
        self._margin = float(np.quantile(residuals, self.target_coverage))
        return self

    def predict(self, prompt: str) -> BudgetDecision:
        if self._weights is None:
            raise RuntimeError("router is not fitted")
        feats = extract_features(prompt)
        feat_arr = np.asarray(feats, dtype=np.float64)
        raw_log = float(feat_arr @ self._weights)
        adjusted_log = raw_log + self._margin
        budget = int(math.exp(adjusted_log))
        clamped = max(self.min_budget, min(self.max_budget, budget))
        return BudgetDecision(
            predicted_budget=clamped,
            raw_log_estimate=raw_log,
            residual_quantile=self._margin,
            feature_vector=feats,
        )

    def predict_batch(self, prompts: Sequence[str]) -> list[BudgetDecision]:
        return [self.predict(p) for p in prompts]

    def save(self, path: str | Path) -> None:
        if self._weights is None:
            raise RuntimeError("router is not fitted")
        payload = {
            "weights": self._weights.tolist(),
            "margin": self._margin,
            "min_budget": self.min_budget,
            "max_budget": self.max_budget,
            "target_coverage": self.target_coverage,
            "l2": self.l2,
            "feature_names": self._feature_names,
        }
        Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BudgetRouter":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        router = cls(
            min_budget=payload["min_budget"],
            max_budget=payload["max_budget"],
            target_coverage=payload["target_coverage"],
            l2=payload["l2"],
        )
        router._weights = np.asarray(payload["weights"], dtype=np.float64)
        router._margin = float(payload["margin"])
        router._feature_names = payload["feature_names"]
        return router
