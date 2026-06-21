# thought-budget-router

Predict the right `max_thinking_tokens` budget per prompt instead of always sending the maximum.

## Problem

Extended-thinking models (Claude with extended thinking, OpenAI o-series) expose a `max_thinking_tokens` knob. Production code almost always hard-codes it to the maximum: 8192, 16384, whatever the provider allows. That choice is safe but wasteful, because the distribution of prompts is heavy-tailed. Most user queries are short clarifications or lookups that need a few hundred reasoning tokens. A small fraction need the full budget. Billing the full budget for every request inflates cost and latency on the easy majority for no gain.

The naive alternatives both fail. Always using the median budget under-allocates on hard prompts, which silently degrades answers when the model gets truncated mid-thought. Letting users pick the budget pushes a choice on them that they have no way to make informed.

## What this does

`thought-budget-router` is a tiny ridge regression that maps a prompt to a predicted thinking budget. You fit it once on a corpus of `(prompt, actual_thinking_tokens_used)` pairs harvested from your model telemetry, and then call `router.predict(prompt).predicted_budget` in the request path. The prediction is a dot product over 11 hand-engineered features, so it adds tens of microseconds, not milliseconds.

The router fits in log space, then adds a calibrated residual quantile so that a configurable fraction of prompts (default 95 percent) end up with a budget at least as large as what they actually needed. That gives you a tunable knob between cost and coverage, instead of a binary choice between "max" and "median."

## Why it is interesting

The cost-saving lever in extended-thinking deployments is not better models or cheaper tokens. It is variable allocation of a budget that is currently allocated as a constant. Most of the relevant signal is already in the prompt's surface features, so the routing model itself can be cheap enough to put in the request path without adding measurable latency. The interesting engineering choice is the calibration step: a pure regression understates the right budget half the time, which is unacceptable. Calibrating with an empirical residual quantile cleanly separates "predict the mean" from "control the coverage," and lets one model serve different cost/coverage trade-offs without retraining.

## Architecture

FigJam board: https://www.figma.com/board/2MGKY5hU1kOYSIuiKdkjsk

The diagram shows the request path (feature extraction, regression, quantile margin, clamp) on one side and the offline training loop (telemetry feedback into the training set) on the other.

```mermaid
graph LR
  A["Prompt"] --> B["Features"]
  B --> C["Ridge regression"]
  C --> D["Quantile margin"]
  D --> E["Clamp"]
  E --> F["max_thinking_tokens"]
```

## Results

![Before vs After](docs/before_after.png)

Numbers from `examples/demo.py` on a held-out test set of 240 prompts drawn from a synthetic workload (55 percent simple, 30 percent medium, 15 percent hard):

| policy           | total thinking tokens | coverage | avg over-allocation |
|------------------|----------------------:|---------:|--------------------:|
| baseline_max     |             1,966,080 |   100.0% |              6218.1 |
| baseline_median  |               193,680 |    53.7% |               167.8 |
| router           |               744,365 |    97.5% |              1146.0 |

The metric is the total `max_thinking_tokens` allocated across the test set, plus coverage (the fraction of prompts whose allocated budget was at least the true required budget). The baseline (`baseline_max`) burns 1.97 million tokens to cover all prompts. The router burns 744 thousand, a 62 percent reduction, while still covering 97.5 percent of prompts. The median-only baseline saves more tokens but under-allocates on nearly half the workload, which is exactly the failure mode this project exists to avoid.

The numbers above are reproducible: `python examples/demo.py` regenerates `docs/before_after.png` and `docs/results.txt` from a seeded synthetic workload.

## How to run it

```
pip install -r requirements.txt
python examples/demo.py
pytest tests/
```

`examples/demo.py` generates the workload, fits the router, evaluates the three policies, prints the table above, and writes `docs/before_after.png` plus `docs/results.txt`.

## Example usage

```python
from thought_budget_router import BudgetRouter, generate_workload

samples = generate_workload(n=1000, seed=0)
router = BudgetRouter(target_coverage=0.95).fit(
    [s.prompt for s in samples],
    [s.true_budget for s in samples],
)

decision = router.predict("Walk through how to debug a flaky test that fails about 5 percent of the time.")
print(decision.predicted_budget)        # e.g. 3041
print(decision.raw_log_estimate)        # log-space estimate before margin
print(decision.residual_quantile)       # the calibrated margin
```

In production you would swap `generate_workload` for your own `(prompt, observed_thinking_tokens)` corpus pulled from model telemetry, retrain on a rolling window, and persist the model via `router.save(path)` / `BudgetRouter.load(path)`.

## Example output

```
Test set size: 240
policy              total_tokens    coverage      avg_over
baseline_max           1,966,080       1.000        6218.1
baseline_median          193,680       0.537         167.8
router                   744,365       0.975        1146.0
```
