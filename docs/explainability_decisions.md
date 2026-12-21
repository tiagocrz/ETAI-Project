# Explainability and open-ended analysis: conclusions and decisions

The notebook `notebooks/08_explainability.ipynb` keeps the method notes and results short. This file holds the
conclusions and decisions behind them, with one heading per notebook section. Numbers are from the final models
(`config.yaml`: random forest classifier, Lasso regressor).

## 2. SHAP values per original column

- The models receive transformed columns (one-hot levels, bins, engineered features). SHAP values add up, so
  `shap_values` sums the values of a categorical's one-hot columns and of a feature's bins into one value per original
  column. The total per purchase does not change, and the client and the interface can show reasons in the columns
  the commercial team knows.
- `check_additivity` allows a gap of 0.02 between base value + contributions and the model's probability: SHAP's
  tree algorithm with a background sample (100 rows) leaves a gap of at most 0.01 on a few rows (3 of 1,000 on the
  random forest), while a mistake in grouping the columns would be far larger.

## 3. Permutation importance

- Measured on later years, with copies of the final pipeline refitted on older years (the same time-ordered folds as
  the nested CV), so it shows what helps predict purchases the model has not seen. One column is shuffled at a time,
  inside the validation year, so no row moves across time.
- Metrics: ROC AUC for the classifier (it does not depend on the decision threshold) and RMSE for the regressor (its
  tuning metric).
- Classifier: the customer's history drives the predictions on later years (purchases and spend in the last year, the
  usual gap between purchases, the number of earlier purchases, all-time spend). Of the purchase itself, only
  `Total Desc_ Linha` matters, partly because it also feeds `discount_share`.
- Regressor: tenure, `Total Desc_ Linha` and `Total Bruto` rank high partly because they feed the engineered ratios
  (`spend_per_tenure_day`, `discount_share`): shuffling the raw column breaks those ratios too.
- Columns at or just below 0 (zone, transport method, number of items) do not help on later years; the small negative
  values are noise.

## 4. Classifier: SHAP (global)

- Explained in probability units (+0.05 = +5 percentage points of chance of returning), with a background of 100
  training rows and 1,000 explained purchases, both sampled from the last `cv.window_years` years, the rows the final
  model was trained on.
- The chance of returning follows the buying rhythm: `purchase_count_365d`, `prior_purchase_count`, `spend_365d` and
  `prior_mean_gap_days` are the top four. More purchases and more spend raise the chance; a longer usual gap lowers it.
- `purchase_count_365d` reaches the model only through its bins, so its effect comes in steps (the clusters in the
  beeswarm).
- A larger `discount_share` goes with a higher chance. This is an association: the data cannot tell whether discounts
  bring customers back or regular customers get larger discounts.
- A higher `prior_min_purchase_value` lowers the chance: customers who only place large orders come back less often
  within 90 days.
- Permutation importance and SHAP agree (Spearman 0.70 on the 26 shared columns). The largest differences are
  `customer_tenure_days` (8th by permutation, 22nd by SHAP) and `Total Desc_ Linha` (1st vs 8th): as raw inputs they
  also feed `spend_per_tenure_day` and `discount_share`, which SHAP counts under those features and permutation
  importance under the raw column.

## 5. Classifier: individual purchases

- The five cases are picked by a fixed rule (95th and 5th percentile of the probability, closest to the threshold,
  median new customer, highest probability among purchases that did not return), so the choice is reproducible. They
  are not a sample, so they say nothing about accuracy.
- High and confidently wrong are two purchases of customer 103940 (237 and 262 earlier purchases, about 50 in the last
  year). Before the second one the customer paused, and nothing in the features announces it. The model keeps a high
  chance for a while because it remembers the history. For the commercial team: a sudden silence from a loyal
  customer is worth a call.
- Low (0.161) and new customer (0.201) are both first purchases. With every history column at 0, each one pulls the
  chance down from the 55% average: the model reads "no history" as "unlikely to return". First purchases are read
  with care, and the client flags them (Welcome action).
- Borderline (0.444, at the threshold): small changes would flip the decision, so for customers like this the
  probability says more than the yes/no.
- LIME settings: 5,000 sampled purchases, rules on quartile bins, gaps filled with the median / most frequent value,
  categories coded as integers, purchase date held fixed; three seeds for the stability check.
- LIME agrees with SHAP on the main reasons and is stable across seeds, but its fidelity is low (R² 0.18 to 0.49,
  0.18 for the borderline purchase, where it even puts `purchase_count_90d` first): a linear model on quartile rules
  imitates the random forest only roughly. Decision: LIME is a second opinion; SHAP, whose values add up to each
  prediction, is what the client and the interface show.

## 6. Regressor: global explanation

- Three views: the coefficients (the Lasso itself, € per standard deviation), SHAP (`LinearExplainer`, exact for a
  linear model) and permutation importance. Only returning customers are explained, because the regressor is trained
  on them and the client only asks it about purchases the classifier expects back.
- Spend over the next 90 days is predicted mostly from past spend: `spend_365d` moves a prediction by about €890 on
  average, then `prior_total_spend`; both raise it.
- For the same spend, more earlier purchases lower the prediction (weight −€522 per std): many purchases for the same
  spend means smaller baskets. Lasso weights are partial effects among correlated columns, so they are read together,
  not one by one.
- A larger order today (`Total Bruto`) and a large `spend_30d` lower the next 90 days' spend, consistent with stocking
  up and then pausing (a hypothesis, not a proven cause). A target window that includes December raises it.
- Lasso keeps 36 of 78 columns; the zone and the transport method get no weight.
- Permutation importance and SHAP agree (Spearman 0.77), with the same caveat as for the classifier: tenure and
  `Total Desc_ Linha` rank higher by permutation because they feed `spend_per_tenure_day` and `discount_share`.

## 7. Regressor: individual purchases

- Cases: predicted spend closest to the 95th and 5th percentile, and the largest gap between predicted and actual
  spend. The largest error is measured with the final model on rows it trained on, so it understates the errors on
  new purchases; it still shows what kind of customer the model cannot capture.
- High spend (predicted €6,622, actual €2,578): a big past spender can still have a quiet quarter; the model
  overestimated this one by €4,000.
- Largest error (predicted €7,196, actual €24,565): a large customer whose next 90 days were far above anything in
  their history. A linear model on history cannot foresee such peaks, which is why each spend prediction is shown with
  its range (± €1,823 for 80% of purchases).
- LIME does not work for the Lasso (fidelity R² about 0). LIME samples every column on its own, which creates
  purchases that cannot exist (a large all-time spend after a few days as a customer). The engineered ratios explode
  on them (`spend_per_tenure_day` reaches tens of thousands against at most 429 in real purchases, `order_vs_usual`
  thousands against 38) and a linear model extrapolates without limit. The random forest is protected because a tree
  never predicts beyond what it saw. Decision: the regressor is explained with SHAP and the coefficients.

## 8. Open-ended: can the outputs be used for decisions?

The client and the interface turn the two predictions into decisions: who to contact, and what a customer is worth in
the next 90 days (expected value = chance × spend). This needs three things: a calibrated chance (otherwise chance ×
spend is off even when the ranking of customers is right), a stated uncertainty for the spend, and knowing which
customers the models work for. All three are checked on the out-of-fold predictions of the nested CV, saved in each
final model's run record, so nothing is retrained and every purchase was predicted by a model that never saw its
validation year.

### 8.1 Calibration

- The chance can be read as a probability: on the diagonal below 50%, slightly above it between 55% and 85% (65%
  predicted, 74% returned), so the model is a little cautious there. Average chance 53.8% against a real 56.4%.
- The Brier score (0.189) is lower than always predicting the return rate in every validation year, so the chances
  stay reliable over time, not only on average.
- "Not expected back" means a lower chance, not no chance: 32% of the purchases below the 0.44 cut still returned.
- Decision: no recalibration. Where the model is cautious it understates chance × spend by up to about 12% (65%
  predicted, 74% returned), and between 40% and 50% it overstates it slightly (45% against 43%). Two customers whose
  expected values are within about 20% of each other can swap places; customers further apart keep their order.

### 8.2 Spend range (split-conformal)

- Method: split-conformal prediction (Lei et al., 2018), with the regressor's out-of-fold errors as the calibration
  set. Chosen because it needs no extra model and no assumption about the shape of the errors, and the margin can be
  recomputed by hand from the run record. The check is time-honest: each validation year gets a margin from the
  earlier years only.
- On average the range keeps its promise over time (79% to 81% of real spends inside, target 80%).
- It does not keep it for every customer, because the margin is the same for everyone while the errors grow with the
  size of the customer: the range is wider than needed below about €1,400 (95% or more inside) and too narrow for the
  largest quarter of forecasts (47% inside, 26% above, 27% below). These are the customers that matter most
  commercially.
- Business meaning: read the spend as a range, not a number. For small customers the forecast says little more than
  "small"; for large customers the real spend can easily be €2,000 above or below the forecast, so targets or stock
  for one large customer should not rest on the forecast alone.
- Limitation and next step: a margin that grows with the forecast (the locally weighted version of conformal
  prediction in Lei et al., 2018) would give narrower ranges for small customers and honest, wider ones for large
  customers. The simple version was kept: its yearly coverage is correct, and the problem is measured in the notebook
  and shown on the interface ("Why customers return"). Each forecast's range is labelled with the coverage measured
  for its size group (e.g. 47% for the largest quarter), not with the 80% average (`size_coverage`).
- The margin comes from the nested-CV models, not from the final model itself. Like the final model, they train on
  sliding windows of up to 6 years (`cv.window_years: 6`; the earliest folds have less data), so their errors are
  taken as representative of the final model's; the yearly check is the evidence.

### 8.3 Errors by customer history

- The classifier works for established customers (5 or more earlier purchases, 81% of the validation purchases: F1
  0.79, Brier 0.183 against 0.235 for a constant).
- For customers with less history it barely beats a constant (Brier 0.222 against 0.224 with 1 to 4 earlier purchases,
  0.184 against 0.189 for new customers). Their average chances are close to their real return rates, but with no
  history the model cannot tell which of them will return.
- The spend error grows with the customer, and the range covers new and young customers well but established ones
  less (79%): the same pattern as by size in 8.2. Only 27 regression rows are first purchases, so that row is a rough
  figure.
- Business meaning: for first and early purchases the model's real message is "we know little yet". A standard
  follow-up (the client's Welcome action) serves them better than acting on the exact chance; the interface shows a
  caution for them.

### 8.4 Business meaning

- Ranking by expected value works: the chance behaves like a probability (8.1), so chance × spend is a fair estimate
  of what a customer is worth in the next 90 days, and the client and interface show it with every prediction.
- The spend is a range: honest year by year, but too narrow for the largest customers, whose real spend falls outside
  it about half the time (8.2). Plans for one large customer should allow for that.
- The models are most useful for established customers (5 or more earlier purchases, 81% of the purchases, F1 0.79).
  For first and early purchases a standard follow-up beats acting on the exact chance (8.3).
- What would improve the outputs: more history per customer, which the company gains with every purchase, and a spend
  range that grows with the forecast.

## 9. Summary

- What drives the predictions: both models rest on the customer's history far more than on the purchase just made.
  The chance of returning follows the buying rhythm (purchases in the last year, earlier purchases, the usual gap); the
  spend follows past spend (last year and all time). Permutation importance and SHAP agree on this for both models
  (Spearman 0.70 and 0.77).
- For the commercial team:
  - Frequent buyers get the highest chances and big past spenders the highest spends. When the model is badly wrong
    about them, it is a pause or a peak that nothing in the data announces (customer 103940; the largest spend error).
    A sudden silence from a regular customer is worth a call.
  - Customers with a long usual gap or few purchases last year get low chances: the natural targets for incentives.
  - A large order now, or a large spend in the last 30 days, comes before lower spend in the next 90 days (a
    hypothesis: stocking up). Following up later is more sensible than right after a big order.
  - First purchases get low chances because there is no history, not because of evidence against them.
  - Larger discounts go with a higher chance of returning, but the data cannot show that discounts cause returns.
- Can the outputs be used for decisions: yes, for ranking customers and above all for established ones. The chance is
  well calibrated (Brier 0.189, better than a constant in every validation year) and the 80% spend range holds year by
  year. Two limits: the range is too narrow for the largest customers, and the chance says little about new and young
  customers.

## Limits

- The explanations describe what the models learned, not causes.
- LIME's local fits are weak for the random forest (R² 0.18 to 0.49) and fail for the Lasso (R² about 0), so it is
  only a second opinion; SHAP's values add up to every prediction (checked by `check_additivity`).
- The 80% spend range holds for customers who do return: the regressor's errors come from returners only. About 27% of
  the purchases the classifier expects back are not followed by another within 90 days (73% of those above the cut
  returned, section 8.1). Their real spend is €0, a case the range was not built for: it holds €0 only when the
  forecast is below the margin (€1,823).
- The expected value (chance × spend) is not validated end to end against the real 90-day spend: out-of-fold spend
  predictions exist only for purchases that returned, because the regressor's nested CV runs on returners. Its use
  rests on the calibration check (8.1) and the spend checks (8.2, 8.3).
