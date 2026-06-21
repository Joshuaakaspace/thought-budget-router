---
title: Stop sending max_thinking_tokens on every prompt
subtitle: A tiny ridge regression that allocates the right reasoning budget per request
tags:
  - llm
  - inference
  - python
  - developer-tools
  - agents
---

Most production code that calls extended-thinking models has the same line buried somewhere: `max_thinking_tokens=8192`. It is the safe default, the one no one gets fired for. It is also the reason your inference bill looks the way it does.

Extended-thinking budgets are a knob, not a constant. The distribution of real user prompts is heavy-tailed. A long tail of short lookups and clarifications genuinely need a few hundred reasoning tokens. A solid middle of medium tasks (refactors, debugging walkthroughs) wants somewhere around two thousand. A thin head of multi-step derivations actually consumes the full eight thousand. If you bill the full budget on every call, you are charging the easy 70 percent of your workload for capacity it never used.

We built `thought-budget-router` to fix exactly that, and to do it cheaply enough that it can sit in the request path.

## The problem with the obvious alternatives

Two naive fixes look reasonable and both fall over.

The first is to drop the budget to the median. Now your simple prompts are cheap, but you under-allocate on the hard ones, the model gets truncated mid-thought, and the answers it returns are subtly worse. The failure is silent, which is the worst kind.

The second is to expose the knob to the caller. This shifts the problem from your bill to your users, who have less information about prompt difficulty than you do.

What you actually want is a function from prompt to predicted budget, with a knob that trades coverage for cost.

## What the router does

The router is a ridge regression in log space over 11 hand-engineered prompt features: character count, word count, math symbol density, code-fence count, question marks, multi-step markers ("first... then... finally"), deliberation markers ("prove", "derive", "compare"), list items, and a couple of character-class ratios. Eleven features, one dot product, microseconds of latency.

Two design choices matter.

The first is fitting in log space. The label, observed thinking tokens, is log-normally distributed in practice, and a linear model on the raw label is dominated by the long tail. Fitting `log(budget)` gives a stable predictor and makes the residuals well-behaved.

The second is the calibration step. A pure regression predicts the conditional mean, which by construction under-allocates half the time. That is unacceptable when the cost of under-allocation is truncated reasoning. So we measure the residuals on the training set, take the 95th percentile, and add it as a constant margin in log space. Now the predictor is conservative by exactly the amount you ask for. Change `target_coverage` and the cost/coverage trade-off moves cleanly, without retraining.

```python
router = BudgetRouter(target_coverage=0.95).fit(prompts, budgets)
decision = router.predict(prompt)
budget = decision.predicted_budget
```

## The numbers

We evaluated on a synthetic 1200-prompt workload (55 percent simple, 30 percent medium, 15 percent hard), held out 240 for testing, and compared three policies.

| policy           | total thinking tokens | coverage |
|------------------|----------------------:|---------:|
| baseline_max     |             1,966,080 |   100.0% |
| baseline_median  |               193,680 |    53.7% |
| router           |               744,365 |    97.5% |

The naive max-budget baseline costs 1.97 million thinking tokens to cover the test set. The router costs 744 thousand, a 62 percent reduction, and still covers 97.5 percent of prompts. The median baseline is cheaper on paper but under-allocates on nearly half the workload, which is the failure mode we built the router to avoid.

The chart for these numbers lives in the repo README at https://github.com/Joshuaakaspace/thought-budget-router, along with the demo script that regenerates them from a seeded workload.

## What was surprising

Two things stood out.

The 11 features are almost embarrassingly simple, and yet they pick up nearly all of the signal we care about. We tried adding sentence count, average word length, and a few transformer-embedding features. None moved coverage by more than half a point. Multi-step markers ("first", "then", "finally", "prove", "analyze") dominate the model's weights on the hard segment of the workload. That tracks intuition: when a user asks for a multi-step derivation, they get one, and the budget for that is large.

The other surprise was how brittle the median baseline was. Even on a workload tuned to be friendly to median allocation (55 percent of prompts are simple), it under-allocated 46 percent of the time. There is no constant budget that is both cheap and safe. You need a function.

## How to try it

```
git clone https://github.com/Joshuaakaspace/thought-budget-router
cd thought-budget-router
pip install -r requirements.txt
python examples/demo.py
pytest tests/
```

The demo prints the table above, writes the comparison chart, and seeds everything for reproducibility. The router itself is roughly 100 lines of code; the only dependency at inference time is numpy.

## What is next

The natural next step is to plug a real telemetry stream into the training set. The synthetic workload here is a stand-in. In production you would log each `(prompt, observed_thinking_tokens)` pair from your model provider, retrain on a rolling window, and persist the model via `router.save(path)`. The 11-feature model is small enough that retraining nightly is essentially free, which means it tracks distribution shift without ceremony.

The other direction worth exploring is per-tenant routing. Different products send very different prompts. A coding assistant and a customer-support bot have wildly different budget distributions. Fitting one router per tenant, with the right features, is straightforward and is likely to recover another 10 to 20 percent of the remaining waste.
