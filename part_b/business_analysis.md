# Part B — Business Case Analysis
## Promotion Effectiveness at a Fashion Retail Chain

---

## B1. Problem Formulation

### B1(a) — ML Problem Formulation

**Target Variable:** `items_sold` — the number of items sold at a given store in a given month under a given promotion.

**Candidate Input Features:**

| Feature Category | Examples |
|---|---|
| Store attributes | store_id, store_size, location_type, monthly_footfall |
| Temporal | month, year, is_weekend, is_festival, is_month_end |
| Promotion | promotion_type (Flat Discount, BOGO, Free Gift, Category Offer, Loyalty Points) |
| Competitive | competition_density |
| Customer demographics | age_group_mix, income_bracket (if available) |

**Type of ML Problem:** This is a **supervised regression** problem. The target variable (`items_sold`) is continuous and numerical. For each store-month-promotion combination, the model learns a mapping from input features to expected sales volume. This is distinguished from classification (which predicts discrete labels) and from unsupervised problems (which have no target).

**Justification:** Since we want to predict *how many* items will be sold — not just whether a promotion is good or bad — regression is appropriate. The output is a quantity that the business will use to rank promotions and select the best one for each store-month context.

---

### B1(b) — Why Items Sold is a Better Target than Revenue

**The core argument:**

Using total sales **revenue** as the target conflates two factors: (1) how many items were sold and (2) the price at which they were sold. Promotions like Flat Discount directly reduce the price per item, meaning that a promotion could move more units yet *lower* total revenue compared to a no-promotion baseline — the model would be penalised for a commercially successful campaign simply because it cut prices.

`items_sold` (sales volume) isolates the *behavioural response* to a promotion — how many customers were motivated to buy — from the *pricing mechanics* that are already fixed by promotion type. This makes the target variable a purer signal of promotion effectiveness.

**Broader principle — Target Variable Selection:**

> **Choose the target that measures what you actually want to optimise, not a proxy that is contaminated by the intervention itself.**

In real-world ML, target variable leakage and contamination are among the most common reasons models perform well on paper but poorly in deployment. When the intervention (discount) directly affects the outcome metric (revenue) through a channel other than the mechanism of interest (customer behaviour), the model cannot separate causal signal from pricing noise. Selecting `items_sold` avoids this confound and produces a model whose predictions are actionable: the marketing team controls *which* promotion to run, not the price; volume is what their decision influences.

---

### B1(c) — Alternative to a Single Global Model

**Problem with a single global model:** A global model trained across all 50 stores treats every store identically. But a rural store's customers may respond strongly to Flat Discount while an urban flagship's customers are driven by Loyalty Points. A single set of feature weights averages out these differences, producing predictions that are mediocre for every store and excellent for none.

**Proposed Alternative — Hierarchical / Clustered Modelling Strategy:**

1. **Cluster stores by profile** using unsupervised learning (K-Means on store attributes: size, location_type, footfall, competition_density). This yields 3–4 store archetypes (e.g., "large urban", "small rural", "semi-urban mid-size").

2. **Train one model per cluster.** Each cluster model is fitted only on data from stores in that group, so it learns promotion response patterns specific to that store type.

3. **Optionally, add store-level fine-tuning** using store fixed effects or store embeddings in a single neural/gradient boosting model, giving each store a learned offset from the cluster baseline.

**Justification:** This approach respects the heterogeneity of the store network without needing a fully separate model per store (which would suffer from insufficient data for small stores). Cluster-level models balance data volume (enough samples per model) with specificity (models trained on stores that genuinely behave similarly). The tiered structure is also interpretable — the marketing team can understand "this is the urban-store model" rather than treating the model as a black box applied uniformly.

---

## B2. Data and EDA Strategy

### B2(a) — Joining Tables and Data Grain

**Table relationships:**

```
transactions   ──── store_attributes  (join on store_id)
     │
     └────────── promotion_details    (join on promotion_id or promotion_type)
     │
     └────────── calendar             (join on date)
```

**Join strategy:**

1. Start with `transactions` as the base table (one row per individual transaction).
2. Left-join `store_attributes` on `store_id` to append store-level fields (size, location_type, footfall, competition_density).
3. Left-join `promotion_details` on `promotion_type` (or a promotion ID if available) to append promotion metadata.
4. Left-join `calendar` on `transaction_date` to append `is_weekend` and `is_festival` flags.

**Grain of the final modelling dataset:**

> **One row = one store × one month × one promotion type**

This means we aggregate from individual transaction-level records to a store-month-promotion summary. The key aggregations are:

- `items_sold` → **sum** of items across all transactions for that store-month-promotion combination (this is the target)
- `footfall` → sum or average depending on how it is recorded
- `competition_density` → take the value for that store (it does not change within a month)
- `is_festival`, `is_weekend` → proportion of days in the month with that flag, or a binary for whether any festival occurred

This grain ensures each row represents one *decision instance* — the marketing team decides which promotion to run per store per month, and the model predicts the resulting volume.

---

### B2(b) — EDA Strategy

**Analysis 1 — Promotion Volume Distribution**
*Chart:* Bar chart of `items_sold` grouped by `promotion_type`.
*What to look for:* Which promotions deliver the highest median and total volume? Is any promotion category consistently underperforming?
*Impact on modelling:* If one promotion type dominates the target distribution, it could bias the model. May need to account for promotion base rates.

**Analysis 2 — Promotion Performance by Location Type**
*Chart:* Grouped box plots — `items_sold` by `promotion_type`, faceted by `location_type` (Urban / Semi-Urban / Rural).
*What to look for:* Interaction effects — does BOGO outperform Flat Discount only in urban areas? Does Loyalty Points underperform in rural areas?
*Impact on modelling:* Detected interactions justify including `promotion_type × location_type` interaction features or separate cluster models (see B1c).

**Analysis 3 — Time Series of Items Sold**
*Chart:* Line chart of monthly total `items_sold` across all stores, from the earliest to latest date.
*What to look for:* Trend (upward/downward growth), seasonality (Christmas peaks, summer troughs), and any structural breaks (e.g., COVID impact, new store openings).
*Impact on modelling:* Strong seasonality → include `month` and `is_festival` as features. Trend → include `year`. Structural breaks → consider using only recent data or adding a regime indicator.

**Analysis 4 — Correlation Heatmap of Numerical Features**
*Chart:* Heatmap of Pearson correlations among `items_sold`, `footfall`, `competition_density`, `basket_size`, `store_size_encoded`, etc.
*What to look for:* High correlation pairs that may indicate multicollinearity (problematic for linear models), and which features correlate most strongly with `items_sold`.
*Impact on modelling:* Collinear features can be dropped or combined via PCA for linear models. High individual correlations with the target validate feature inclusion.

**Analysis 5 — Festival and Weekend Effects**
*Chart:* Side-by-side bar charts comparing mean `items_sold` on festival vs non-festival days and on weekends vs weekdays.
*What to look for:* Do festivals significantly boost volume? Is the effect uniform across promotion types?
*Impact on modelling:* Confirms the importance of `is_festival` and `is_weekend` as features; may reveal interaction with promotion type.

---

### B2(c) — Handling Promotion Imbalance (80% No-Promotion)

**How the imbalance affects the model:**

When 80% of transactions have no promotion, a regression model fitted on this data is implicitly trained mostly on non-promotion behaviour. The model learns a strong bias toward predicting "no-promotion-level" sales, and its estimates for promotion scenarios may be imprecise because they are trained on far fewer examples. The model may underestimate the magnitude of promotion uplift.

**Steps to address it:**

1. **Sample weighting:** Assign higher `sample_weight` to promotion rows during model fitting (e.g., weight non-promotion rows by 0.2 and promotion rows by 1.0). Most scikit-learn estimators accept `sample_weight` in `fit()`.

2. **Stratified sub-sampling:** Undersample non-promotion records to create a more balanced training set. This is appropriate if the non-promotion volume is very large; keep the full test set unaltered to evaluate on the real distribution.

3. **Separate models for promotion vs no-promotion:** Train one model on the no-promotion baseline and a second model on promotion records only. At inference, predict from the promotion model and use the baseline model as a counterfactual for calculating lift. This is actually the more analytically powerful approach — it allows the team to estimate "how many *additional* items does this promotion generate above baseline?"

4. **Feature engineering — add a `has_promotion` binary flag** so the model explicitly learns the promotion-on vs promotion-off regime difference.

---

## B3. Model Evaluation and Deployment

### B3(a) — Train-Test Split, Metrics, and Interpretation

**Setting up the split:**

With three years of monthly store-level data (36 months × 50 stores), use a **temporal (walk-forward) split**:

- **Training set:** First 27 months (75% of time period, ~1,350 store-month records)
- **Validation set:** Months 28–30 (used for hyperparameter tuning)
- **Test set:** Most recent 6 months (held out until final evaluation, ~300 records)

For robust evaluation, use **walk-forward cross-validation** (time-series cross-validation with an expanding window): train on months 1–12, validate on months 13–15; then train on 1–15, validate on 16–18; and so on. This produces multiple validation estimates without any data leakage.

**Why a random split is inappropriate:**

A random split mixes future months into training and past months into test. This constitutes **temporal data leakage** — the model trains on future patterns and is evaluated on the past, which is the reverse of how it will be used. It also fails to test whether the model generalises to new time periods, making the evaluation metric unrealistically optimistic.

**Evaluation Metrics:**

| Metric | Formula | Business Interpretation |
|---|---|---|
| **RMSE** | √(mean(actual − predicted)²) | Penalises large errors heavily. A model with RMSE = 50 items is, on average, off by ~50 items — this translates to potential overstock or understock cost. |
| **MAE** | mean(|actual − predicted|) | The average absolute error in items. More interpretable for operations: "on average, our prediction is off by X items per store per month." |
| **MAPE** | mean(|actual − predicted| / actual) × 100 | Percentage error — useful for comparing across stores with different volume levels. A MAPE of 10% means predictions are within 10% of actual sales. |
| **R²** | 1 − SS_res/SS_tot | Proportion of variance explained. R² of 0.80 means the model explains 80% of volume variation — the remainder is due to unobserved factors. |

For this business problem, **MAE and MAPE** are most actionable — they directly communicate prediction error in units the marketing and operations teams understand.

---

### B3(b) — Explaining Different Recommendations via Feature Importance

**Scenario:** Model recommends Loyalty Points Bonus for Store 12 in December, but Flat Discount for Store 12 in March.

**Investigation approach using feature importance:**

1. **Global feature importances** (from Random Forest or SHAP): Identify which features drive predictions overall. If `month` and `is_festival` are in the top 5 most important features, it immediately signals that timing is a key driver.

2. **Local (instance-level) explanation with SHAP values:** For each of the two store-month instances, compute SHAP values to see which specific features pushed the prediction toward each promotion type. In December:
   - `month = 12` (holiday season) → high SHAP value for Loyalty Points (customers make repeat purchases for gifts)
   - `is_festival = 1` → further boosts loyalty-programme effectiveness
   
   In March:
   - `month = 3` → lower spending season → price sensitivity increases → SHAP pushes toward Flat Discount
   - `competition_density` may be higher in March (competitor sales) → price-based promotion more competitive

3. **Counterfactual analysis:** Predict `items_sold` for Store 12 in December under all five promotions and rank them. Repeat for March. Show the marketing team the ranked table — they can see not just the recommendation but the predicted uplift difference between the top and second-best option.

**Communicating to the marketing team:**

Present a simple table like this:

| Promotion | Dec Predicted Items | Mar Predicted Items |
|---|---|---|
| Loyalty Points Bonus | **1,450** | 980 |
| Flat Discount | 1,320 | **1,180** |
| BOGO | 1,200 | 1,050 |
| Free Gift | 1,100 | 920 |
| Category Offer | 1,050 | 890 |

Then explain in plain language: "The model has learned that Store 12's customers respond more to loyalty rewards in the holiday season, when they are making repeat purchases as gifts. In March — a lower-spend month with higher local competition — customers are more price-sensitive, making a direct discount the stronger driver."

This narrative bridges the quantitative output to the team's domain knowledge and makes the recommendation trustworthy rather than a black-box verdict.

---

### B3(c) — End-to-End Deployment and Monitoring

**1. Saving the Model:**

After final training, serialise the complete pipeline (preprocessor + model) using `joblib`:

```python
import joblib
joblib.dump(pipeline, 'models/promotion_recommender_v1.pkl')
```

Version the model file (e.g., `_v1`, `_v2`) and store it in a cloud bucket (AWS S3 / GCS) alongside a metadata JSON file recording: training date range, feature list, hyperparameters, and test-set performance metrics.

**2. Preparing and Feeding Monthly Data:**

At the start of each month, an automated ETL pipeline:

1. Queries the transactions database for the previous month's store-level summaries.
2. Joins store attributes, promotion calendar, and festival flags (same logic as training joins).
3. Applies identical feature engineering steps (date extraction, aggregation to store-month grain).
4. Loads the saved pipeline: `pipeline = joblib.load('models/promotion_recommender_v1.pkl')`.
5. Calls `pipeline.predict(new_month_df)` to generate `items_sold` predictions for all 50 stores × 5 promotions (250 predictions).
6. Selects the promotion with the highest predicted `items_sold` per store and writes recommendations to a dashboard / marketing operations system.

**3. Monitoring for Model Degradation:**

Deploy three layers of monitoring:

| Layer | What is Monitored | Alert Threshold |
|---|---|---|
| **Data drift** | Distribution of input features (e.g., `competition_density`, `footfall`) compared to training distribution using Population Stability Index (PSI) | PSI > 0.2 on any key feature → investigate |
| **Prediction drift** | Distribution of predicted `items_sold` over time | Mean prediction shifts > 2 standard deviations from training-period mean → flag |
| **Outcome monitoring** | Compare predicted `items_sold` to actual `items_sold` once actuals are available (1–2 month lag) | MAPE on rolling 3-month window exceeds 15% → trigger retraining review |

**Retraining trigger:** If outcome monitoring reveals MAPE degradation, or if a major external event occurs (new competitor entry, economic shock, policy change), initiate a scheduled retrain using all available data up to the current date. Use the same temporal cross-validation procedure to evaluate the new model before promoting it to production. Keep the previous model in staging so it can be rolled back instantly if the new model underperforms on live traffic.

**Deployment architecture summary:**

```
[Monthly ETL] → [Feature Store] → [pipeline.predict()] → [Recommendation API]
                                          │
                              [Monitoring Dashboard]
                                     ↓ (if drift detected)
                              [Retraining Pipeline]
                                     ↓
                              [Model Registry (versioned)]
```

This setup ensures the model operates autonomously month-to-month while providing the guardrails needed to detect and respond to performance degradation before it causes significant business harm.
