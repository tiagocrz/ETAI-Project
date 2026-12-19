# EDA decisions: the reasoning

The notebook `notebooks/01_eda.ipynb` keeps the results short. This file holds the longer reasoning behind them,
with one heading per notebook section. Numbers are from `train.csv` unless test is named.

## 1. Data card

Every column gets one role before anything else. A column that is not listed under `features` in `config.yaml`
never reaches the model, and no error tells you, so the data card makes sure nothing is left out by accident.

- `ID` is the row key, unique in both files. The Kaggle file is matched on it.
- `customer_id` repeats across rows (a customer has several purchases). It is the join key to `clientes.csv`. It is
  not a feature.
- `purchase_date` is not a feature as raw text, only through the calendar features computed from it. Test is
  strictly later than train (`docs/data_notes.md`, "Customers and time"), so the models are validated the same way:
  on later years, trained on earlier ones (README, "How we got here"). A customer-grouped split was tried first, but
  it mixes the years, so it trains on purchases that come after the ones it validates.
- `days_since_previous_purchase`, `prior_mean_gap_days` and `purchase_count_90d/180d/365d` reach the model only as
  their bins (`<column>_bin`, `docs/binning_decisions.md`). The EDA studies them as raw columns with the other 21
  numeric features, since the bins come later.
- `random_noise` carries no information (7.5). It served as a sanity check while feature selection was built
  (anything ranked below it is suspicious) and is left out of the final feature set.
- Dropped: `Total Liquido` and `Total a Pagar` (exact combinations of other amounts, 4.2),
  `prior_mean_purchase_value` (total / count, 4.1) and `document_series` (a time marker with no signal, 7.3). They
  stay in the data but are never features (`Total a Pagar` still feeds the engineered `order_vs_usual`).

## 2. Targets

- `repeat_purchase_90d` is about 56% / 44%, so no resampling is needed.
- The return rate per year moves between 0.48 and 0.63 with no trend. 2025 has only 78 rows, so its rate is noisy.
- `spend_next_90d` is only filled for customers who came back. 229 returning customers have no spend, which leaves
  3,425 rows for the regression stage.
- Spend has a long right tail: half spend under about 1,000 EUR, the max is 25,654 EUR, and the mean is about twice
  the median. The largest values are all different and there are no zeros or negatives, so they look like real
  customers, not a cap or a placeholder. A target transform for regression can be tested later.

## 3. Placeholders and category spellings

`.isna()` only finds cells that are already empty. A missing value can also hide as text in a numeric column
(`"-"`, `"?"`), as a second spelling of a category, or as an impossible number.

- Only the categoricals and the date are read as text, so no text token hides in a numeric column.
- Every category value follows `<label> <number>`. Stripping spaces or lowercasing merges no levels.
- Every date parses. The 65 missing dates are the 65 empty rows (section 6).
- Placeholders are found by comparing the max with the 99th percentile. `prior_mean_purchase_value` and
  `spend_365d` reach exactly 1,000,000,000 (16 and 15 rows in train, 2 and 2 in test). Nobody spends a billion euros
  per purchase, so it means "unknown" and becomes NaN. Because test has them too, the rule belongs in
  `cleaning.py`, which runs on every file.
- `Total Desc_ Global`, `prior_max_purchase_value` and `Total Portes` are 15-28 times their 99th percentile, but
  they are not one repeated value, so they are just large.

## 4. Invalid values

### 4.1 Negative values

Counts, amounts and day differences can't be negative. Only `random_noise` is allowed below zero.

- `days_since_previous_purchase` and `prior_mean_gap_days` are always exactly -4 when negative. That is a code, not a
  measurement. An impossible value that isn't empty still has to be treated as missing, so it becomes NaN. The real
  value can then be calculated from the other gap column, tenure and the prior purchase count (8.3, 9.1).
- `prior_mean_purchase_value` equals `prior_total_spend / prior_purchase_count` in 99.2% of valid rows, and all 16
  negatives are that value with the sign flipped. Since the column is total / count by construction, it adds nothing
  the model doesn't already have, so it is dropped. That also removes its placeholders (3.3) and inflated values
  (4.2), and all its errors are in this column only: total and count are never negative or placeholders. If it is
  ever kept, recompute it from total / count instead of imputing it.
- `spend_365d` negatives are different amounts, probably sign-flipped (e.g. -753.51 where total spend is 753.51).
  They become NaN and are imputed, not flipped back. See "Why `spend_365d` becomes NaN" below.

### 4.2 Columns that disagree with each other

The placeholders and negatives are blanked first, so these checks only find new problems.

Rules that hold in every row, in both files:

- `Total Liquido = Bruto - Desc Linha - Desc Global` and `Total a Pagar = Liquido + Imp`. Not errors, but they make
  these columns exact linear combinations of the others (VIF confirms it in 8.1).
- The rolling windows are nested (30d <= 90d <= 180d <= 365d) and the 365-day count never exceeds the prior purchase
  count, so the windows only count earlier purchases, as a feature known at purchase time should.
- First purchases (`prior_purchase_count == 0`) are exactly the rows with tenure 0.

Three rules break, in about 0.7% of rows each: `prior_mean_purchase_value` not equal to total / count (46 train,
7 test), `prior_max_purchase_value` larger than all purchases together (45, 6), and `spend_365d` larger than all-time
spend (39, 7). The values look normal on their own, so only a cross-column rule catches them. They become NaN.

Why both totals are dropped: the six money columns carry only four independent pieces of information (matrix rank
4). Dropping only `Total Liquido` is not enough, because `Total a Pagar = Bruto - Desc Linha - Desc Global + Imp`
still holds without it.

### 4.3 From findings to cleaning

Two kinds of action, in two places:

- Blank impossible values. This looks at one row at a time and keeps every row, so the same code runs on train,
  test and client input. It goes in `src/cleaning.py`.
- Drop columns that only repeat other columns. They leave through the feature list in `config.yaml`, so their errors
  never need fixing.

After cleaning, 145 train rows (2.2%) and 21 test rows lose at least one value, no row is dropped, and every rule
holds in both files. `spend_365d` collects three kinds of error: 15 placeholders + 15 negatives + 39 above all-time
spend = 69.

### Why `spend_365d` becomes NaN instead of being fixed

`spend_365d` is what the customer spent in the 365 days before this purchase, so it can't be negative or larger than
`prior_total_spend`. Unlike the mean purchase value, no other column holds its exact value:

- `prior_total_spend` is only an upper bound. The real value is anywhere between 0 and that total.
- The negatives look sign-flipped, but only 3 of the 15 equal the total exactly. For the other 12 the flipped value
  is possible, not confirmed.

So any fix would be a guess. As NaN, the Pipeline's imputer treats it like any other gap.

## 5. Duplicates

- No fully duplicated row and every `ID` is unique.
- Ignoring `ID`, 10 rows repeat another row, but all of them are empty rows (section 6). They look the same because
  almost every value is missing, not because a purchase was entered twice.
- `ID` is only a row key, so the stronger check is the purchase itself: the same customer on the same date. No pair
  repeats, in either file or across them. Nothing is dropped.

## 6. Missing values

Before choosing a fill you need to know why the value is missing:

- structural: the value can't exist (a first purchase has no previous purchase). A rule explains it exactly.
- MCAR: missing completely at random, not linked to anything observed. A simple fill is fine.
- MAR: linked to other observed columns. A fill that uses those columns is defensible.
- MNAR: linked to the hidden value itself. Can't be tested on observed data.

The gaps fall into four groups: the regression target (2.3), 65 rows where every feature is empty (only `ID`,
`customer_id` and the class target are filled, none in test), the history columns (mostly structural), and about 3%
each in `payment_type`, `salesperson`, `transport_method`, `warehouse` and `spend_365d`.

### 6.1 Structural gaps

The history gaps follow the number of prior purchases exactly: with 0 prior purchases (603 rows) every history
column is empty, with 1 (445) the spread of purchase values and both gap columns are empty (one value has no spread,
and gaps are measured between prior purchases), and with 2 (365) only the spread of gaps is empty.

These gaps mean "not enough purchases yet", not lost data, so a missingness test doesn't apply and a median would
invent a history the customer doesn't have. The fill has two steps.

Step 1, always (a fixed rule in `clean()`, nothing fitted): 0 where 0 really means "nothing yet", NaN where 0 would
mean something else.

| Column | Empty when prior purchases are | Fill | Why |
|---|---|---|---|
| `prior_min_purchase_value`, `prior_max_purchase_value` | 0 | 0 | No earlier spend, consistent with `prior_total_spend` |
| `prior_std_purchase_value` | 0 or 1 | 0 | Zero or one value has no spread |
| `prior_std_gap_days` | 2 | 0 | One gap has no spread |
| `prior_std_gap_days` | 0 or 1 | NaN | There are no gaps at all |
| `days_since_previous_purchase` | 0 | NaN | 0 would mean "bought again the same day", a very active customer, the opposite of a first purchase (33% return vs 58%) |
| `prior_mean_gap_days` | 0 or 1 | NaN | 0 would mean "buys extremely often" |

Step 2, one of two options (`preprocessing.structural_gaps`). `config.yaml` uses the second, which works for every
model; which one suits the tree models better is a CV comparison for the modelling stage:

- Models that handle NaN (XGBoost, LightGBM, HistGradientBoosting, and scikit-learn's random forest and decision trees
  since 1.4) keep the NaN. They learn a separate branch for missing, so "no history yet" stays visible.
- Models that can't (logistic regression, KNN, SVM, neural networks) get a constant outside the real range (-1) plus
  two flags, so a filled value can't pass for a real one: `is_first_purchase` (`prior_purchase_count == 0`) for
  `days_since_previous_purchase`, and `no_prior_gap` (`prior_purchase_count < 2`) for the two gap columns. This is
  `StructuralGapFiller` in `src/preprocessing.py`.

Only rows below each column's minimum number of prior purchases are touched.

### 6.2 The gaps that are left

After removing the structural gaps and the empty rows, seven columns still have gaps, 3.0-3.6% each (the dropped
`prior_mean_purchase_value` is not counted).
`docs/data_notes.md` first described five of them as missing together, but each has about 195 gaps and any two share
at most 7 rows. The data notes saw about 260 per column because 65 of those are the empty rows, which every column
shares.

### 6.3 Mechanism test

Each gap indicator is cross-tabulated against every other column, with a chi-square test and bias-corrected
Cramér's V. Numeric columns are cut into quintiles so they can be cross-tabulated. The targets are left out, so the
label doesn't steer the cleaning.

With about 6,500 rows even tiny links get small p-values (`payment_type` x `commercial_zone`: p = 1.6e-06 with
V = 0.066), so V decides: under 0.1 weak (MCAR), 0.1-0.2 borderline, 0.2 or more a pattern (MAR).

One result was borderline: `days_since_previous_purchase` x `transport_method`, V = 0.100. Its second strongest link
was only 0.025, which already points to MCAR. `transport_method` has 80 levels, many with one or two rows, and sparse
tables inflate chi-square. With rare levels grouped, V falls to 0.011 (and from 0.087 to 0.046 for `warehouse`). So
every remaining gap is MCAR.

MCAR means a simple fill is defensible, and no column needs a model-based imputer for MAR reasons. A model-based
imputer can still guess better when the other columns are informative, so section 9 tests it. The values blanked in
section 4 are errors, not gaps, and few (at most 1.2% per column), so they get the same fill.

### 6.4 Does the gap carry information?

The mechanism test decides how to fill. Whether to also add a `<col>_was_missing` flag depends on whether rows with a
gap behave differently, so the return rate is compared between missing and present, among rows where the value
should exist.

- The seven MCAR gaps: differences of a few points, p-values 0.12-0.96, except `warehouse` (0.636 vs 0.557,
  p = 0.036). With seven tests, one p-value near 0.04 is what chance alone gives, and 6.3 found its gaps random. So no
  `_was_missing` flags, not even for `warehouse`.
- First purchases: 33% return against 58%, the strongest signal in the section. It is already a feature
  (`prior_purchase_count == 0`), so the structural gaps need no extra flag, as long as their fill doesn't hide it. NaN
  for trees shows it, and the flags of 6.1 show it for the other models.
- The 65 empty rows: 51% return against 56%. They have a label but no features, so they would be filled entirely with
  imputed values and teach the model nothing. They are dropped from training (`drop_empty_rows`, called in
  `train.py`). Test has none, so every test row still gets a prediction.

## 7. Distributions by class

All of section 7 (except 7.4) works on a copy with the section 4 values blanked, so a 1e9 placeholder doesn't squash
every plot, without the 65 empty rows and without the three columns dropped in 4.3.

### 7.1 Shape and separation

The separation plot asks whether customers who come back (class 1) differ from those who don't (class 0), and in
which columns. A small example with one column, days since the previous purchase:

| Purchase | Days since previous purchase | Came back within 90 days? |
|---|---:|---|
| A | 20 | yes |
| B | 30 | yes |
| C | 40 | yes |
| D | 90 | no |
| E | 100 | no |
| F | 120 | no |

The median of those who came back is 30, of those who didn't 100, and 30 / 100 = 0.3: returning customers bought much
more recently, so the column is a strong clue. If both medians were about 60 the ratio would be 1 and the column
would give no clue. The plot does this for every numeric column, on a log scale so that 2x higher and 2x lower have
the same length. Only ratios of 1.5x or more either way are labelled.

Findings:

- Every column except `customer_tenure_days` and `random_noise` is right-skewed (skewness 2-27). `Total Portes` (84%)
  and `Total Desc_ Global` (98%) are almost always 0, and the 30- and 90-day windows are 0 for 67% and 45% of rows.
  Trees don't mind. For linear models a transform is worth trying (7.4).
- History separates the classes most: returning customers have 2.8x the prior purchases, 3.7x the prior spend, and
  bought last 37 days ago instead of 105 (0.35x). Their gaps are shorter (0.55x) and their smallest purchase is lower
  (0.52x). The rolling windows behave the same way (`spend_180d` 4.6x).
- The current purchase separates little: `Total Bruto` is 1.26x (median 493 vs 390), `Custo` and `N_ Detalhes` are
  close to 1. Line discounts show 10x (median 27 vs 3), but that is inflated because class 0's median is close to 0.
  A fairer view: 70% of returning customers get a line discount against 53%, and the average discount is 136 vs 82
  (about 1.65x).
- Columns whose class-0 median is 0 (`Total Portes`, `Total Desc_ Global`, the 30- and 90-day windows) can't get a
  ratio, and neither can `random_noise` (median near 0). The box plots in 7.2 show them. The numbers behind both plots
  are in `shape`.

### 7.2 Box plots by class

- Amounts overlap almost completely. Line discounts are clearly higher for class 1.
- `Total Portes`, `Total Desc_ Global` and `invoice_count_current_purchase` are the same value (0, or 1 invoice) for
  nearly every row, so they carry little information.
- Every history column shifts. The smallest purchase is lower for returning customers, which fits having more
  purchases (more chances of a small one). Count, spend and tenure probably overlap, which section 8 checks.
- Recent activity is the clearest signal: the median 30- and 90-day counts are 0 for class 0, and the median 90-day
  count is 1 for class 1. The two `random_noise` boxes are identical.

### 7.3 Categorical features

For each level: purchases, customers behind them, and the share followed by another purchase within 90 days
(average 0.56). Levels under 20 purchases are left out, because a handful of rows can show any rate. The customer
count matters because a level far from the average with few customers may describe those customers, not the level.

- `document_series` is dropped (decided with the group). The return rate is 56% in all three series, so no signal,
  and it records when a purchase was made, not anything about it: Series 3 and 1 stop in 2021 and every purchase
  from 2022 on is Series 2, so future purchases will almost all be Series 2. Both reasons come from train only, so
  looking at test played no part in the decision. What is dropped is absolute time: a series (or a year) that future
  purchases never have again. The month does come back every year, so feature engineering can still use the season
  (`month`, `window_has_august`, `window_has_december`).
- Some extreme levels are really a few customers: payment 9 (95%) is 502 purchases from 10 customers, transport 11
  (98%) and 33 (97%) come from 2 customers each, and transport 42 (80%) from one. These describe who the customer is,
  not a habit. A model can memorise them. Most test customers (184 of 206) are already in train, so that can carry
  over to test; the time-ordered CV folds, which validate on later years like test, show whether it does.
- Some differences are real: salesperson 4 is lower (39%) across 1,461 purchases and 199 customers.
- `commercial_zone` is 97% zone 4, and zones 6 and 7 have one purchase each. Test has zones 1 and 5, never seen in
  train, covering 21% of test. The encoder ignores unseen levels (`handle_unknown="ignore"`).

### 7.4 Skewness: which columns to transform

Trees only use the order of values, so skew doesn't affect them. Models that use coefficients or distances
(logistic and linear regression, KNN, SVM, neural networks) get pulled by long tails. Not every column needs a
transform, and not every column needs the same one, so the choice is made by a rule instead of by eye:

- Skewness about 0 is symmetric, above 1 is highly skewed (a common rule of thumb).
- Yeo-Johnson (`PowerTransformer`) has one parameter, λ, picked by maximum likelihood to bring the column closest to
  normal. λ = 1 changes nothing, 0.5 is close to a square root, 0 is the log. Unlike the log it accepts zeros and
  negatives.
- A column is transformed when its skewness is above 1 and Yeo-Johnson brings it between -1 and 1.

The data is train after `clean()`, without the empty rows, each column without its NaN. This only decides which
columns are transformed. In the Pipeline, λ is fitted again on the training rows of each fold.

Results:

- 21 of 26 columns pass. Their skewness falls from 2-9 to under 0.8.
- λ differs per column. It is close to 0 (0.01-0.10) for `days_since_previous_purchase`, `prior_purchase_count`,
  `Total Bruto` and `spend_90d`, where a log would be right. It is 0.2-0.35 for `prior_max_purchase_value`,
  `prior_std_purchase_value`, `spend_365d` and `prior_total_spend`, where a log goes too far
  (`prior_max_purchase_value` from 3.7 to -2.0). The count windows get a negative λ, stronger than the log.
- `Total Desc_ Global` (98% zeros) and `Total Portes` (84%) are a spike at 0 plus a few large values: a transform
  moves the spike but can't spread it (they stay at 7.5 and 1.8). `invoice_count_current_purchase` has 5 values and
  stays at 3.9. These three are left as they are.
- `spend_30d` and `purchase_count_30d` pass but are still 67% zeros: only the values above 0 are reshaped.
- `customer_tenure_days` (0.63) and `random_noise` (0.05) are already about symmetric.
- `config.yaml` lists 16 of the 21 in `transform_columns`: the five binned-only columns (section 1) reach the model
  as bins, which a transform doesn't change.

The structural fill and the transform: `StructuralGapFiller` puts -1 in the structural gaps before the transform, so
9-16% of rows sit at -1 in three columns when λ is fitted. That spike moves λ from 0.08 to 0.23 for
`days_since_previous_purchase` and from 0.13 to 0.35 for `prior_mean_gap_days`, so their skewness ends at 0.4-1.1
instead of about 0. That is still most of the way down from 6.6-9.2, and -1 still lands below every real value
(about -1.3), so the flags still mark the filled rows. We keep the simple order. If CV shows the models that need
the transform suffer, the transform can move before the structural step. Since feature engineering, the two day
columns reach the model only as bins, so this now matters for `prior_std_gap_days` (still a feature), and for the day
columns only if they are switched back on.

### 7.5 `random_noise`: does it carry information?

The brief asks whether it holds useful information. The earlier looks (medians in 7.1, box plots in 7.2, r = -0.012
in the data notes) only catch a straight-line link, so it is checked further: against the targets with mutual
information, which catches a link of any shape; against time and the other columns, in case it is a hidden marker of
when the purchase was made or of another value; and per customer, since a value fixed per customer would let a tree
recognise customers (7.3). Where no standard test fits, the noise is shuffled 200 times and the 95th percentile of the
shuffled results is the bar.

- Shape: a standard normal (mean -0.02, std 1.00, skewness 0.05), the same in test (mean 0.04, std 1.02,
  Kolmogorov-Smirnov p = 0.12). Its only gaps are the 65 empty rows.
- Target: ROC AUC 0.495. The return rate per decile stays between 0.51 and 0.60 with no pattern (chi-square
  p = 0.22). Mutual information is 0.005, below the 0.010 that shuffled noise reaches. With spend among returners,
  Spearman 0.011 (p = 0.52).
- Hidden marker: at most |r| = 0.035 with any of the 25 numeric features (`prior_total_spend`), within what 25 tests
  give by chance and negligible in size; 0.018 with the purchase date (p = 0.14); no difference between the levels of
  any categorical (smallest Kruskal-Wallis p = 0.10, `salesperson`).
- Customer: among customers with two or more purchases, the customer explains 0.077 of its variance, about what
  shuffled noise gives (95th percentile 0.077). A value fixed per customer would be close to 1.

Decision: it carries no information, so it stays as a sanity check, as decided in the data card. A selector that
keeps it, or a feature ranked below it, is suspect. Distance-based steps weigh it like any other column, which is one
reason the KNN imputer lost in 9.2.

## 8. Multicollinearity (VIF)

A correlation compares two columns at a time. VIF also catches a column that is a combination of several others:
each numeric feature is regressed on all the others and VIF = 1 / (1 - R²). Under 5 is fine, 5-10 high, above 10 very
high, and a huge value means an exact linear combination.

- Computed with scikit-learn's `LinearRegression` (statsmodels is not on the allowed library list, and the formula
  is the same).
- Only complete rows (4,487 of 6,469), since linear regression can't use NaN. Most of the rows left out have fewer
  than 3 prior purchases. A second column fills gaps with the median and keeps all rows, as a check.
- The targets are not involved.

### 8.1 Before the drops

With `Total Liquido` and `Total a Pagar` back in, the five amounts get an infinite VIF: each is fitted exactly (R² = 1)
by the others, so they are an exact linear combination. `prior_mean_purchase_value` gets only 1.3 although it is
total / count, because VIF only sees linear combinations. Ratios have to be checked directly.

(The placeholders and negatives of all raw columns, the dropped ones included, are blanked first, as in 4.2. Left in,
the 1e9 codes of `prior_mean_purchase_value` add enough rounding error to turn the infinite VIFs into 5,000-700,000.)

### 8.2 VIF of the features we keep

- The largest VIF is 25.7, so no exact redundancy is left.
- The rolling windows are the most collinear (`purchase_count_180d` 25.7, `purchase_count_365d` 18.7,
  `purchase_count_90d` 14.0, `spend_365d` 13.9, `spend_180d` 11.8), because each window contains the shorter ones.
  Neighbouring windows correlate at 0.91-0.95.
- `Total Bruto` (11.4) and `Total Imp_` (7.5): VAT is 23% of the net amount in 86% of rows (0%, 6% or 13% in the
  rest), so tax follows the amount closely but not exactly.
- History is 5-8: `prior_total_spend` overlaps with last year's spend (r = 0.81) and `prior_max_purchase_value` with
  the spread of purchase values (0.86), but each still has information of its own.
- The median-filled column agrees, except the two gap columns (5.4 and 4.7 fall to 1.7), because a median in the
  structural gaps doesn't follow the relation between them.

### 8.3 `prior_mean_gap_days` is a ratio

The mean gap is the time from the first to the last prior purchase divided by the number of gaps. Tenure counts from
the first purchase and `days_since_previous_purchase` from the last, so mean gap = (tenure - days since previous) /
(count - 1). It holds in all 5,031 rows where it can be checked. So its VIF (5.4) understates the overlap.

### 8.4 What lowers VIF, and what raises it

- Rewriting the nested windows as non-overlapping slices (0-30, 31-90, 91-180, 181-365 days) is one-to-one, so no
  information is lost. With slices (and without `prior_mean_gap_days`) only `Total Bruto` stays above 10, and columns
  above 5 fall from 12 to 7.
- On a plain `log1p` scale, dropping `prior_mean_gap_days` lowers the max VIF from 93.5 to 38: the log turns the ratio
  into a difference, which VIF does see.
- The log scale creates new collinearity in the value history (`prior_total_spend` 36, `prior_purchase_count` 33,
  `prior_max_purchase_value` 30, `prior_std_purchase_value` 28): total spend is roughly count x typical purchase, and
  the log turns that product into a sum.

### 8.5 Conclusions

Collinearity makes coefficients unstable and hard to read for linear models, KNN, SVM and neural networks. Trees pick
one column per split and aren't hurt.

- `prior_mean_gap_days` is kept (decided with the group). Dropping it would follow the rule used for
  `prior_mean_purchase_value`, but trees can't divide one column by another, so the ready-made ratio may help them.
  For linear models, keep regularisation on. Feature engineering later passes it to the model as its bin
  (`prior_mean_gap_days_bin`) and inside `recency_ratio`, instead of as the raw column. The formula also has a use of
  its own: it recovers most gaps in the two gap columns exactly (9.1).
- The nested windows: feature engineering passes the 90-, 180- and 365-day counts to the model only as bins, and the
  spend windows stay nested, so linear models keep regularisation on. Slices (8.4) would lower VIF further; they are
  not built, and trees don't need them.
- If the log transform is used, keep regularisation on and don't read single coefficients as effects.
- Feature importance: correlated columns share importance. SHAP or permutation importance can split the credit
  between `purchase_count_180d` and `purchase_count_365d`, or give it all to one, so each looks weaker than the window
  group as a whole. Read importances per group (current purchase, history, windows), and when a selector drops one of
  two correlated windows, don't take that as proof the window is useless.
- The regression stage uses the same features, so the same applies to a linear regressor there.

## 9. Imputation

Data: train after `clean()`, without empty rows. With `structural_gaps: keep_nan` (trees that handle NaN,
`numeric_imputer: none`) every numeric gap stays NaN. The numeric fills are for `constant_with_flags`, which works for
every model and is what `config.yaml` uses.

### 9.1 Every gap has one treatment

Before anything else, `clean()` fills what it can calculate exactly (`recover_gap_identity` in `cleaning.py`):

- with one prior purchase, days since previous purchase = tenure;
- with two or more, `days_since_previous_purchase` and `prior_mean_gap_days` follow from each other, tenure and the
  prior purchase count (8.3).

This fills 201 of the 209 gaps in `days_since_previous_purchase` and 203 of the 211 in `prior_mean_gap_days`, where
they should exist, including most of the -4 codes. Only rows missing both gap columns (or tenure) keep a gap: 8 in
each. A recovered value is calculated, not guessed, so it is better than any imputer.

After that, a gap is structural (never imputed, 6.1), blanked in cleaning (section 4), or missing in the raw data
(MCAR, 6.2-6.3). The last two get the same fill. To impute: `spend_365d` (264: 69 blanked + 195 MCAR),
`prior_max_purchase_value` (45, all blanked), 8 each in the two gap columns, and about 195 in each of the four
categoricals. `prior_std_gap_days` only has structural gaps.

### 9.2 Numeric gaps: which imputer guesses best

Hide values we know, fill them, and measure how far off each guess is. Candidates: median, mean, KNN (average of the
5 most similar rows, on standardised columns), and iterative (each column with gaps predicted from all the others by
linear regression, repeated until the guesses settle).

- The same steps run first as in the Pipeline: `StructuralGapFiller`, then Yeo-Johnson on the 7.4 columns. Guesses
  are transformed back, so errors are in days or euros.
- Grouped by customer: a customer's purchases share most of their history, so an imputer that sees the same
  customer's other rows looks much better than it will on new customers. With `GroupKFold` on `customer_id` (5 folds),
  each imputer is fitted on 4/5 of the customers, and on the other 1/5 one column at a time is hidden in every row
  where it should exist. Error: mean absolute error averaged over folds. This is stricter than the models'
  time-ordered CV: in the Pipeline the imputer is fitted on earlier years, where most of the same customers appear,
  so its real error is probably lower.
- Set in advance: a model-based imputer must beat the median clearly, not by a few percent, otherwise we keep the
  median because it's simpler to explain.

Results:

- The iterative imputer's error is 0.21-0.46 times the median's: `spend_365d` 940 vs 4,449 euros,
  `prior_max_purchase_value` 381 vs 1,747, `days_since_previous_purchase` 35 vs 82 days, `prior_mean_gap_days` 27 vs
  57. It works because these columns are tied to others: last year's spend to the shorter windows and total spend,
  the gap columns to tenure and each other. The regression finds those links.
- Mean and median are almost the same, because after Yeo-Johnson the columns are about symmetric.
- KNN is worse than the median (1.17-1.67x): its distance weighs every column equally, `random_noise` included, so
  the nearest rows aren't similar in the columns that matter.
- With only the 21 transformed columns as inputs, the error for `days_since_previous_purchase` rises from 35 to 52
  days, because `customer_tenure_days` isn't among them. So the imputer comes after the transform and sees all numeric
  columns together.
- The test for the two gap columns hides values in every row where they exist, so it still measures guessing
  quality, even though only 8 real gaps are left in each.

### 9.3 Categorical gaps

scikit-learn's iterative imputer only fills numbers, so for the categoricals the choice is the most frequent level or
a separate `"missing"` level. 6.4 found the gaps don't change the return rate, so a separate level carries no
information. The most frequent level is right 73% of the time for `payment_type`, 65% for `salesperson` and 99.7% for
`warehouse`. `transport_method` has 80 levels and its top one covers only 18%, so any guess is weak, but it's 196 rows
(3%) with no signal in the gaps. Most frequent is used for every model, since the categorical imputer runs in every
Pipeline.

### 9.4 Options in `config.yaml`

- Trees that handle NaN: `structural_gaps: keep_nan`, `numeric_imputer: none`.
- Every model: `structural_gaps: constant_with_flags`, `numeric_imputer: iterative`. This is what `config.yaml` uses;
  which of the two suits the tree models better is a CV comparison for the modelling stage.
- All models: `categorical_imputer: most_frequent`, `cleaning.recover_gap_identity: true`.
- `keep_nan` also works with the vote selector: its mutual-information and L1 voters vote on a median-filled copy,
  and the model still gets the NaN.

Since feature engineering, `days_since_previous_purchase` and `prior_mean_gap_days` reach the model only as bins, where
every gap left, structural or not, is the bin's missing group (-1). The fills above apply to them if they are switched
back on in `features.numeric`. The engineered ratios that need history (`recency_ratio`, `spend_per_tenure_day`,
`order_vs_usual`) get the structural treatment of 6.1: NaN under `keep_nan`, or -1 plus the flags
(`preprocessing.structural_gap_min_prior`), so the imputer never invents a history for them.

## 10. Customer table (`clientes.csv`)

A join gives every purchase of a customer the same value, so a column from it can tell customers apart but never two
purchases of the same customer.

### 10.1 What the table holds

- `address`, `company_name`, `postal_code`, `street`, `city`, `postal_area` and `municipality` have 183 to 1,141
  levels, so each level is one customer or a few. A model could only memorise customers with them, which helps only
  the customers it has already seen, never new ones (10.3).
- `customer_type` is empty.
- Candidates left: `country_or_region` (11 levels), `commercial_region` (37), `island` (10, about half empty) and
  `customer_since_year` (12 years).

### 10.2 The candidates

Customers have very different numbers of purchases (up to 277). Measured per purchase, a level holding a few very
frequent customers looks linked to the target only because of them (like payment 9 in 7.3). So the return rate is
averaged within each customer first, and each customer counts once. These rates are lower than 56% because customers
who come back often also have many purchases.

- `country_or_region` repeats `commercial_zone` (Cramér's V 0.89), already a feature, and only 2 levels have 20 or
  more customers.
- `commercial_region`: V = 0.25 per purchase, but among the 6 larger regions the per-customer rate only moves between
  0.19 and 0.33. The per-purchase link comes from a few frequent customers.
- `island` is empty for about half the customers (probably those not on an island) and flat per customer
  (0.26-0.34).
- `customer_since_year` is never later than the purchase, so it is known at purchase time. In 69% of rows it is just
  the year of the first purchase, which tenure already gives in days. It varies per customer (0.14-0.35), but it is a
  calendar year: it correlates with the purchase year (0.39), and new customers get years the model has never seen,
  the same problem as `document_series`: absolute time (7.3).

### 10.3 Time-ordered CV

The outer folds of `main.py train` (each of the last 5 years validated on a model trained on the years before it),
with each candidate added in turn and the three non-redundant ones together. No tuning: each model keeps its config
params, so only the joined columns change. Two models: the random forest of `config.yaml` and a logistic regression
with the non-tree settings (7.4 and 9, one-hot bins).

- The forest gains a little with every candidate (+0.003 to +0.005 ROC AUC; `commercial_region` is better in 4 of 5
  years), against a spread of about 0.035 between validation years.
- The logistic regression loses a little with every one (`commercial_region` -0.003, better in 1 of 5 years), so the
  models don't agree on the direction.
- The forest's gain fits it recognising customers rather than learning about regions: per customer the rates are flat
  (10.2), and the time folds validate on later purchases of the same customers. That carries over to test only for
  the customers already in train (184 of 206), never to new ones.

Earlier check: before the CV became time-ordered, the same test ran on customer-grouped 5-fold CV
(`StratifiedGroupKFold`). Every change was within 0.006 ROC AUC (baseline 0.774 for the forest, 0.775 for the logistic
regression), against fold-to-fold noise of about 0.025, and the models disagreed then too (`customer_since_year` +0.002
for the forest, -0.002 for the logistic regression; all three together -0.006 for the logistic regression). Both CV
designs lead to the same decision. The table is kept in the notebook.

### 10.4 Decision

No column is joined (`data.clientes_columns: []`): no gain outside the noise, and no agreement between the models.
Not joining keeps the pipeline simpler, and the client needs no extra lookup. `join_clientes` in `src/data.py` stays,
so a column can still be tried by adding it to `clientes_columns`. One idea worth passing on: years since the
customer registered, at the time of the purchase (purchase year - `customer_since_year`), differs from tenure in about
a third of rows. That would be feature engineering in `FeatureEngineer`, not a join.

## 11. Outliers

"Outlier" covers three different things, and each is checked on the data where it shows:

| Kind | What it is | Checked on | Where |
|---|---|---|---|
| Invalid | breaks a domain rule (1e9, -4, a sign flip) | raw values | 3-4: NaN in `cleaning.py` |
| Extreme | a valid value far out in one column's tail | cleaned values, in euros, days and counts | 11.2 |
| Anomalous | each value is plausible, the combination is rare | the preprocessed features | 11.3 |

Extremes are judged in real units, because plausibility is a business question and after a transform the tail looks
ordinary. Anomaly detectors compare rows across all columns at once, so they need every column as a number, without
gaps and on one scale. That is the output of preprocessing, which is also where such a step would sit in the Pipeline.

The usual objection to this order is that the extremes then pull the fitted preprocessing: the scaler's mean and
spread, Yeo-Johnson's λ, the imputer's regressions. Here that is what should happen. The extremes are real and kept,
so the fitted steps meet them at prediction time too. Yeo-Johnson runs before the imputer (9.2), so its regressions
work on the compressed scale, where the tails pull much less. And an imputed value is a guess near the typical value,
so imputing can only make a row look more ordinary, never flag it (the gaps are about 3% per column).

### 11.1 Invalid values

Done in sections 3-4 and applied by `cleaning.py` to every file. After cleaning every rule holds (4.3).

### 11.2 Extreme values

For each numeric feature: the maximum against the 99th percentile, and how many customers the top 1% of rows (65)
come from. A tail from a single customer could be one bad record. A tail spread over many customers is how the column
is.

- Current purchase: the maximum is 2.5-4x the 99th percentile, and the top 1% comes from 20-41 customers per column.
  `Total Desc_ Global` (28x) and `Total Portes` (15x) are almost always 0, so any fee is far out.
- Timing history: also 28-60 customers. The longest gap, 3,199 days, is a customer coming back after almost 9 years,
  inside the 9.6 years the data covers.
- Value and count history: the top 1% comes from 1-9 customers, and for the counts from one, the customer with 276
  purchases, who has the largest counts by construction. These rows pass every rule between columns (11.3).

Nothing is removed or capped. Trees only use the order of the values, so a cap would only merge the tail into one
value. For the linear regressor, pulling the tails in with Yeo-Johnson (7.4) was tested at the modelling stage and made
Lasso worse (`docs/final_model_decision.md`), so the tails stay as they are. The tail of the spend target (2.5) is for
the regression stage.

### 11.3 Anomalous combinations

Two detectors, Isolation Forest (about 0.5 for an ordinary row, towards 1 for an anomaly) and the Local Outlier Factor
(LOF, about 1 ordinary, above 1.5 clearly sparser than its neighbours), are fitted on all of train. This is a diagnosis.
As a pipeline step, a detector would be fitted on each fold's training rows and would score validation, test and
client rows without seeing them.

They run on the training rows as a distance-based model gets them: structural fill, Yeo-Johnson, iterative imputer,
standard scaler and one-hot categories (7.4, 9), 144 columns, 105 of them one-hot. The scaler and the transform are
switched on only for this check, in a copy of the config. The preprocessing's own options are used instead of a
separate scaler because that is what an anomaly step would receive in the Pipeline, and because `build_preprocessor`
scales only the numeric columns. A scaler over everything would also blow up the one-hot columns of rare levels (a
level held by 1% of rows would become about 10), and LOF would mostly find rare levels. Without the scaling, the money
columns would decide which rows are near each other. The scaler is the standard one, not the robust one: `Total
Portes` and `Total Desc_ Global` have an interquartile range of 0, which the robust scaler leaves unscaled.

The distance is Euclidean over all columns, each counting the same. A different category level adds as much as a gap
of 1.4 standard deviations in a numeric column, and `random_noise` counts as much as any real feature. Two of these
choices were checked by changing them: without Yeo-Johnson a third of LOF's top 5% changes (215 of 323 rows kept),
so the transform decides what "unusual" means (without it the money columns weigh more); without `random_noise` 282
of 323 stay, so it matters little (7.5).

- No two rows are identical (`random_noise` alone makes each unique), so the LOF rule that k must exceed the largest
  group of identical rows doesn't bind, and the top 5% barely changes between k = 20 and k = 50 (253 of 323 shared).
- Isolation Forest stays at or below 0.53, so no row reaches the usual 0.6 cut: with 105 one-hot columns, random cuts
  isolate rows poorly. 29 rows pass 0.5. LOF puts 71 rows above 1.5 for both k: the robust ones, high whatever the
  neighbourhood size, so not an artefact of one k.
- The two agree little (76 of 323 rows shared in their top 5%): one measures distance from every row, the other
  sparseness compared with a row's own neighbours.

The detectors also work as an audit of the cleaning. The rules only catch the problems someone thought to check; a
detector surfaces whatever is unusual across all columns, with no rule needed. If the most unusual rows turn out to
be consistent purchases, no kind of error slipped past the rules.

The audit: the 71 robust LOF rows and the 29 Isolation Forest rows above 0.5 (9 in both) were checked against the
section 4 rules and against new checks between columns that cleaning doesn't make (count x min <= prior total <= count
x max, days since previous <= tenure, a purchase in the last 30 or 365 days if and only if the previous one was within
them, spend in a window if and only if a purchase in it, line discount <= gross, tax <= 23% of net, at least one line
item, cost <= net, cost above 0). They were also read one by one.

- No flagged row breaks a rule or a new check, except for cost (below). The new checks hold in every other row too,
  so the cleaned data is consistent beyond what cleaning enforces.
- The flagged rows are real purchases from 58 and 25 customers (at most 3 rows from one): big first orders, rare
  category levels, and in every robust LOF row a value beyond 3 std, mostly a shipping fee or global discount, or an
  order far from the customer's usual (`order_vs_usual`, `recency_ratio`). Binary flags are left out of that count,
  because a 0/1 flag at 9% ones sits at about 3 std whenever it is 1.
- What makes a row unusual here is sometimes the scaling of a column that is almost always 0, not a strange purchase.

Cost, which no rule covered:

- Cost above net, a sale where the goods cost the company more than the customer paid: 39 rows (0.6%), 4 in test,
  from 25 customers. Median 1.22x the net, a few 3-5x, and one customer has 7, all with about 60% line discounts.
  Selling below cost is possible (deep discounts, clearance), and the cost often looks like a calculated average
  (values such as 6,897.230661), which makes a sale slightly below it more likely. So it is not invalid. The
  detectors flagged only one: cost / net is not a column, so only a rule between the two columns finds it.
- Cost 0: 486 rows (7.5%), 28 in test (2.8%), with nothing between 0 and 0.37 EUR. These purchases have few lines
  (median 2 against 11), are whole-euro amounts more often (37% against 9%), reach 9,763 EUR, and come from 154
  customers who also have 3,102 purchases with a cost, so it is a kind of invoice, not a kind of customer. The share
  peaks in 2019-2020 (12%) and is 4% since 2022, in line with test. A 0 may mean "not recorded" or "no cost" (a
  service), and the data can't tell which. They return more often (0.68 against 0.56).
- Both are kept as they are. Neither is impossible, trees can split 0 off on its own, and it carries signal. As NaN,
  the imputer would invent a cost and lose it.

Do unusual purchases return differently? The target is used only to judge the score, not for cleaning.

- Isolation Forest: the top 5% return about as often as the rest (0.53 against 0.56, p = 0.34). The most ordinary
  tenth returns least (0.43), so the score holds some information (ROC AUC 0.57), but part of it is first purchases
  (55% of the rows above 0.5), which the model already sees.
- LOF: the top 5% return a little less (0.50 against 0.56, p = 0.03, optimistic because one customer's rows are not
  independent), and the tenths are flat (0.50-0.60). ROC AUC 0.52.
- At the very top (the 71 and 29 rows) the return rate is lower (0.42 and 0.28), partly because many are first
  purchases (33% return, 6.4). The groups are small.
- Rescaling a score (squaring it, for example) can't change this: trees and ROC AUC only use the order of the rows.
- Test is only slightly more unusual than train: scored by the detectors fitted on train, 6-7% of test rows are above
  train's 95th percentile, against 5%.

### 11.4 Decision

- No row is removed, not even from training only: the extreme and unusual rows are real purchases, test holds the
  same kind, and every test row needs a prediction.
- No column is capped: trees only use the order, and for the linear regressor Yeo-Johnson was tested and made Lasso
  worse (`docs/final_model_decision.md`).
- No anomaly score is added as a feature: LOF's carries almost no signal, and part of Isolation Forest's is first
  purchases, already a feature. It can still be measured in CV at the modelling stage, which needs an anomaly step in
  the Pipeline after preprocessing and before selection.
- `Custo` above net and `Custo` = 0 stay as they are.

If the anomaly score is tried later, the step works like this. It appends one column, `anomaly_score`, to every row:
training, validation and test rows and a client purchase, since the model can only use a column every row has. The
detector is fitted on the training rows of each fold, and every row is scored on its own against those rows (LOF needs
`novelty=True` for that). So a test row's score uses only that row and the training data, as the brief requires, and
it is no more leakage than an imputer fitted on train and applied to test. It would leak if the detector were fitted
on test rows, or on all labelled rows before the CV split. The detectors never see the target (test rows have none);
the target only judges whether the score is worth keeping, as in 11.3. The score is relative to the training rows, so
the same purchase can score slightly differently in each fold.

Nothing changes in `cleaning.py` or `config.yaml`.

## Summary and decisions

The verdict table at the end of the notebook lists every issue and its action. The sections above give the reasons
for each row.

### Left for the next stages

What the EDA deliberately doesn't decide:

- Regression target: the 229 returning customers with no `spend_next_90d` (2), and a transform for its long tail.
- Structural gaps for tree models: `keep_nan` or `constant_with_flags` (6.1, 9.4), compared in CV.
- Bins or raw columns: whether a bin replaces its raw column (`docs/binning_decisions.md`), compared in CV.
- Feature selection (`notebooks/04_feature_selection.ipynb`): `random_noise` served as its sanity check and is left
  out of the final feature set.
- A feature idea: years since the customer registered (10.4).
- Anomaly score as a feature: not expected to help (11.3); measuring it needs an anomaly step in the Pipeline (11.4).
- `Custo` = 0 for linear models: a 0/1 flag would keep the zeros apart from small costs (11.3). Trees don't need it.
