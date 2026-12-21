# Binning decisions

Which numeric features get binned, with which cuts, and which are left as they are. The evidence comes from section 1 of `notebooks/03_feature_engineering.ipynb`.

Edges checked with `rate_by_bin` on the early years (before 2020-02-18) and confirmed on the later years. The rates below are early → later. Each binned feature gets its own group for missing values (first purchases, coded `-1`).

Set in `features.binning` of `config.yaml` (see "Binning" in the README). Each bin is added as a `<feature>_bin` column next to the original.

> **Encoding the bins.** `binning.encode: ordinal` codes the groups as ordered integers (0, 1, 2, …). That suits tree models, which can split anywhere along the order. For **linear models (e.g. logistic regression) use `binning.encode: onehot`**, one 0/1 column per group: `spend_90d_momentum` is U-shaped and `gap_regularity` rises then falls, so as ordered integers they are still non-monotonic, and a linear model can only fit one slope to them. With one column per group, each group gets its own weight.

## Business cuts

Fixed edges in `config.yaml`, chosen for what they mean, so they are not tuned to the labels.

| Feature | Cuts | Groups | Return rate per group (early → later) | Why |
|---|---|---|---|---|
| `days_since_previous_purchase` | 15, 91, 366 | < 2 weeks · 2 weeks–90 days · 90 days–1 year · 1 year+ | 0.79 / 0.67 / 0.37 / 0.27 → 0.76 / 0.68 / 0.42 / 0.30 | The big drop is at the 90-day target window; flat between 15 and 90 days |
| `prior_mean_gap_days` | 15, 31, 91 | every < 2 weeks · < 1 month · < 90 days · 90 days+ | 0.90 / 0.78 / 0.66 / 0.35 → 0.96 / 0.86 / 0.70 / 0.36 | The usual rhythm compared with the 90-day window; 91–180 and 181+ had the same rate, so merged |
| `purchase_count_90d` | 1, 2, 3, 5 | 0 · 1 · 2 · 3–4 · 5+ | 0.37 / 0.56 / 0.73 / 0.86 / 0.97 → 0.39 / 0.58 / 0.70 / 0.84 / 0.99 | Steady rise; capped at 5+, where almost everyone returns |
| `purchase_count_180d` | 1, 2, 4, 8 | 0 · 1 · 2–3 · 4–7 · 8+ | 0.36 / 0.41 / 0.59 / 0.81 / 0.97 → 0.32 / 0.42 / 0.58 / 0.79 / 0.98 | Same, for 6 months |
| `purchase_count_365d` | 3, 6, 12, 24 | 0–2 · 3–5 · 6–11 · monthly (12–23) · twice a month+ (24+) | 0.37 / 0.53 / 0.79 / 0.95 / 0.99 → 0.31 / 0.51 / 0.78 / 0.97 / 1.00 | Same, for the year; 0 and 1–2 purchases had similar rates, so merged |

## Learned cuts

6 equal-sized groups (`binning.n_bins`), the same quantile edges as the notebook (`quantile_edges` in `src/features.py`), learned inside the pipeline on each training fold. Not `KBinsDiscretizer`: it fails on missing values, and `gap_regularity` is missing for customers with fewer than 2 purchases, which should stay their own group.

| Feature | Shape | Why learned |
|---|---|---|
| `gap_regularity` | Rises from 0.46 to 0.81, then falls to 0.67 (later: 0.32 → 0.74 → 0.70) | Not monotonic and stable over time, but no value has a business meaning |
| `spend_90d_momentum` | U-shape: big drop 0.69, about no change 0.38, big rise 0.82 (later: 0.66 / 0.35 / 0.72) | A U-shape a linear model can't see; its euro amounts drift over the years, so fixed cuts would age |

## Not binned

| Feature(s) | Reason |
|---|---|
| `prior_purchase_count` | Same shape in both periods, but every group's rate drops 10–20 points later (e.g. 11–20 purchases: 0.70 → 0.48): the count means less as history accumulates, and binning doesn't fix that |
| `customer_tenure_days` | Only day 0 differs, which `is_first_purchase` already flags; 69% of test rows are in the 5+ years group, which the early years don't contain |
| `recency_ratio` | Only 4+ differs (0.45 → 0.43), with ~100 rows per period and 17 test rows: too few for a group |
| `month` | Quarters are flat (0.49–0.60), and single months shift between periods; `window_has_august` / `window_has_december` cover the seasons |
| `spend_per_tenure_day`, `spend_*`, `purchase_count_30d` | Monotonic and stable: trees already handle them; for linear models a log transform fits better than groups |
| Current-purchase amounts (`Total *`, `Custo`, `N_ Detalhes`), `order_vs_usual`, `discount_share`, `count_trend_90d` | Small `rate_range` or groups that overlap: no signal worth binning |

## How the bins reach the model

Each binned feature reaches the model only as its bin: the five raw columns with business cuts are left out of `features.numeric`, and `gap_regularity` and `spend_90d_momentum` out of `features.engineered`. The groups carry the cuts above, the open top group caps values that keep growing over time (test rows above the training range), and one-hot groups let the linear models use the non-monotonic shapes.
