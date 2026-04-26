# Theory Answers: Promotion Effectiveness at a Fashion Retail Chain

---

## B1. Problem Formulation — 8 marks

### (a) ML Problem Formulation — 3 marks

**Target Variable:** `items_sold` — the number of items sold at a given store in a given month.

**Candidate Input Features:**
- **Store characteristics:** `store_id`, `store_size`, `location_type`, `competition_density`, monthly footfall
- **Temporal features:** `month`, `year`, `is_weekend`, `is_festival`, `is_month_end`
- **Promotion features:** `promotion_type` (Flat Discount, BOGO, Free Gift, Category-Specific, Loyalty Points Bonus)
- **Interaction features (engineered):** promotion × location_type, promotion × store_size, promotion × month (to capture differential effects)
- **Historical features:** lag of `items_sold` from prior months, rolling averages

**Type of ML Problem:** This is a **supervised regression** problem. The target `items_sold` is a continuous numerical variable, and labelled historical data (past transactions with known outcomes) is available for training.

**Justification:** Framing it as regression is appropriate because we want to predict the *magnitude* of sales volume, not just whether volume is high or low. The output is used to compare predicted `items_sold` across the five promotion options for each store each month — the promotion with the highest predicted value is recommended. Regression preserves the ordinal and cardinal differences between predictions, which is essential for ranking promotions meaningfully.

---

### (b) Why Items Sold is More Reliable Than Revenue — 3 marks

**The case for `items_sold` over revenue:**

Revenue (total sales value) is the product of `items_sold × average_selling_price`. Average selling price is not constant — it fluctuates due to seasonal markdowns, dynamic pricing, product mix shifts, and the promotions themselves (e.g., a 30% Flat Discount mechanically reduces revenue per item). This means a promotion that increases item volume could *decrease* revenue if the discount is deep enough, making revenue an unstable and misleading performance signal for evaluating promotion effectiveness.

`items_sold` directly measures **customer response to the promotion** — whether it successfully drove purchase behaviour — without confounding from pricing decisions that are made independently of the promotion strategy.

**Broader principle — Target Variable Stability:** This illustrates the principle that the target variable should be *causally close to the intervention being modelled* and *free from confounders introduced downstream in the value chain*. In real-world ML projects, practitioners must carefully distinguish between the *outcome they care about* (ultimately, profit) and the *outcome their model can reliably learn* (volume). Using a target that is contaminated by factors outside the model's scope (pricing, margin) increases label noise, makes the model harder to train, and produces recommendations that are difficult to trust and explain. A reliable target is one the model has a clean causal signal to learn.

---

### (c) Single Global Model vs. Alternative Strategy — 2 marks

**Problem with a single global model:** A single model trained across all 50 stores assumes that the relationship between promotions and sales is identical everywhere. This is unlikely — an urban flagship store with high footfall and affluent customers will respond very differently to a Loyalty Points Bonus than a rural small-format store. The global model's coefficients or feature importances will represent *average* effects, washing out local patterns and producing poor recommendations for stores that deviate from the average.

**Proposed Alternative — Hierarchical / Store-Cluster Modelling:**

1. **Cluster stores** into groups (e.g., 4–6 clusters) using store characteristics: `location_type`, `store_size`, `competition_density`, demographic proxies. This is an offline, one-time step.
2. **Train one model per cluster**, so each model learns promotion-response patterns specific to that type of store. Stores within a cluster share enough similarity that pooling their data is beneficial, while the between-cluster differences are modelled separately.
3. **Optionally**, implement **mixed-effects regression** (or Bayesian hierarchical models) where a global prior is shared across stores but each store is allowed a deviation (random effect). This provides regularisation — stores with little data borrow strength from the global model, while high-data stores specialise.

This strategy respects the heterogeneity of the store network without requiring 50 separate models that would each have insufficient training data.

---

## B2. Data and EDA Strategy — 10 marks

### (a) Table Joins and Data Grain — 4 marks

**Source Tables:**
1. `transactions` — one row per transaction, contains `store_id`, `transaction_date`, `items_sold`, `promotion_type`
2. `store_attributes` — one row per store, contains `store_id`, `store_size`, `location_type`, `competition_density`, footfall
3. `promotion_details` — one row per promotion type, contains discount depth, eligibility, category scope
4. `calendar` — one row per date, contains `is_weekend`, `is_festival`, `month`, `year`

**Join Strategy:**
- Aggregate `transactions` to **store × month** grain first: `GROUP BY store_id, year, month` → `SUM(items_sold)`, `promotion_type` (assuming one promotion per store-month)
- Left-join `store_attributes` on `store_id`
- Left-join `promotion_details` on `promotion_type`
- Left-join `calendar` on `year`, `month` (using the month's representative date or aggregated flags)

**Final Grain:** One row = one store × one calendar month × one promotion. Each row represents the aggregate sales performance of a single store during a single month under a specific promotion.

**Key Aggregations before modelling:**
- `items_sold` → `SUM` per store-month
- `is_weekend` and `is_festival` → `MAX` or `SUM` of days per month (e.g., number of festival days in the month)
- `transaction_count` → `COUNT` of transactions (a proxy for footfall, useful as a feature)
- `avg_basket_size` → `SUM(items_sold) / COUNT(transactions)`

---

### (b) EDA Before Modelling — 4 marks

**Four Key Analyses:**

**1. Promotion × Items Sold Distribution (Box plots per promotion type)**
*What to look for:* Whether `items_sold` distributions differ meaningfully across the five promotion types. Large between-group differences confirm that promotion type is a predictive feature. Overlapping distributions would suggest limited signal.
*Modelling implication:* If one promotion dominates everywhere, the task becomes trivial; if effects are mixed and store-dependent, it confirms the need for interaction terms or a store-stratified model.

**2. Time Series Plot of Monthly Items Sold (aggregated across all stores)**
*What to look for:* Seasonality patterns (e.g., peaks in festive months), long-term trend (growth or decline), and structural breaks. Inspect whether festival months visually spike above baseline.
*Modelling implication:* Strong seasonality → include `month` and `is_festival` as features and consider whether the model needs explicit seasonality components. A structural break (e.g., COVID) → stratify training data to post-break period only.

**3. Heatmap: Promotion Type × Location Type → Mean Items Sold**
*What to look for:* Interaction effects — does BOGO work better in urban stores while Loyalty Points Bonus works better in rural ones? Cells in the heatmap with notably high or low values flag important interactions.
*Modelling implication:* Statistically significant interaction effects justify engineering `promotion_type × location_type` interaction features, or justify the cluster-based modelling strategy described in B1(c).

**4. Correlation and Distribution of Numerical Features**
*What to look for:* Outliers in `competition_density`, `items_sold`, or footfall that could distort model training. Skewed distributions that benefit from log-transformation. High inter-feature correlations that could cause multicollinearity in linear models.
*Modelling implication:* Log-transform right-skewed features before scaling. Remove or combine highly collinear features. Flag outlier stores for investigation (e.g., a store with `items_sold = 0` for a month may be closed — this row should be excluded).

---

### (c) Handling Promotion Imbalance (80% No-Promotion) — 2 marks

**How the imbalance affects the model:**
If 80% of records have no promotion, the model has far more exposure to the no-promotion condition than any of the five promotion types. This means: (a) the model learns the *baseline* (no-promotion) sales relationship very well, but the promotion-specific patterns are underfit due to limited examples; (b) when making predictions for promotion scenarios, the model extrapolates from a sparse region of the feature space, increasing uncertainty and potential bias.

**Mitigation Steps:**

1. **Reframe the task:** Restrict the training data to promotion-active months only, and model the *uplift* (delta in items_sold vs. a non-promotion baseline) rather than absolute items sold. This removes the no-promotion rows from the learning objective entirely.

2. **Oversample promotion records:** Use stratified sampling to over-represent underrepresented promotion types in the training set, or apply `class_weight`-style sample weighting in tree-based models to amplify the loss on promotion examples.

3. **Add no-promotion baseline as a feature:** Compute each store's rolling average items sold during non-promotion months and include it as a numerical feature. This encodes the baseline explicitly, allowing the model to focus on learning how each promotion *deviates* from it.

4. **Report per-promotion-type errors during evaluation:** Overall RMSE would be dominated by the no-promotion majority. Compute RMSE and MAE separately for each promotion type to detect which promotions the model predicts poorly.

---

## B3. Model Evaluation and Deployment — 12 marks

### (a) Train-Test Split and Evaluation Metrics — 4 marks

**Setting Up the Split:**
With three years of monthly data across 50 stores, the dataset has approximately 1,800 store-month records (50 stores × 36 months). The appropriate split is a **temporal hold-out**:
- **Training set:** Months 1–30 (first 2.5 years, e.g., Jan 2022 – Jun 2024)
- **Test set:** Months 31–36 (final 6 months, e.g., Jul–Dec 2024)

For more rigorous evaluation, **time-series cross-validation** (walk-forward validation) is preferred: train on months 1–12, test on 13–14; then train on 1–14, test on 15–16; and so on. This produces multiple evaluation windows, reducing the dependence on a single split choice.

**Why random split is inappropriate:** A random split allows future data to appear in the training set (data leakage). The model would learn temporal patterns from the future — seasonality peaks, trend — that it would not know at deployment time. Test-set performance would be artificially inflated and fail to predict real-world degradation.

**Evaluation Metrics:**

- **RMSE (Root Mean Squared Error):** Penalises large prediction errors more than MAE. Relevant here because significantly over- or under-predicting items sold in a high-volume store (e.g., urban flagship) has disproportionate business consequences. Report RMSE in units of items sold for interpretability.

- **MAE (Mean Absolute Error):** Average absolute prediction error. More interpretable day-to-day — "our model is off by 42 items on average." Less sensitive to outlier months (e.g., a single extreme festival spike), giving a more stable measure of typical performance.

- **MAPE (Mean Absolute Percentage Error):** Normalises errors by the actual value, allowing fair comparison across stores of different size. A rural store selling 100 items and an urban store selling 1,000 items should not be evaluated on the same absolute scale. Business interpretation: "The model is within 12% of actual for 80% of store-months."

- **Per-Promotion Recommendation Accuracy:** Binary metric — for each store-month in the test set, did the model recommend the same promotion that actually delivered the highest sales? This directly measures the practical utility of the system.

---

### (b) Feature Importance for Explainability — 4 marks

The model recommends Loyalty Points Bonus for Store 12 in December and Flat Discount in March. To investigate and communicate this to the marketing team:

**Step 1 — Local Feature Importance (SHAP Values):**
Compute SHAP (SHapley Additive exPlanations) values for Store 12's December and March predictions. SHAP values decompose each prediction into additive contributions from each feature, attributing credit fairly across interactions. The marketing team receives a ranked table such as:

| Feature | December Contribution | March Contribution |
|---------|----------------------|--------------------|
| `month = 12` | +38 items | – |
| `is_festival = 1` | +24 items | +4 items |
| `promotion_type = Loyalty Points` | +19 items | −8 items |
| `promotion_type = Flat Discount` | −6 items | +22 items |

**Step 2 — Narrative Explanation:**
Translate SHAP values into business language: "In December, Store 12 is in a peak festival period with high repeat-visitor traffic. The model has learned from historical data that loyal, returning customers in this period respond strongly to Loyalty Points — they intend to return anyway and the bonus accelerates their spend. In March (a non-festival, low-footfall month), the store needs to attract new or lapsed customers, and the Flat Discount has historically driven the strongest volume uplift among occasional shoppers."

**Step 3 — Cross-Reference with Historical Data:**
Show the marketing team a simple pivot table of actual `items_sold` by promotion type for Store 12 in December and March over prior years. If SHAP findings align with the empirical pattern in the raw data, confidence is high. If they diverge, the model may be extrapolating — flag this as a limitation.

---

### (c) Deployment, Monitoring, and Retraining — 4 marks

**Saving the Model:**
Serialise the trained scikit-learn `Pipeline` (including the `ColumnTransformer` preprocessor and the regressor) using `joblib.dump('model_pipeline.pkl')`. This ensures all preprocessing steps (one-hot encoder vocabulary, StandardScaler parameters) are bundled with the model and applied consistently to new data, preventing training-serving skew.

**Monthly Inference Process:**
1. At the start of each month, extract the latest store attributes, competition density, and calendar features (month, is_festival, is_weekend count) from the data warehouse.
2. Construct a **candidate dataset** with 250 rows (50 stores × 5 promotion types) where each row represents a hypothetical store-promotion pair for the upcoming month.
3. Load the pipeline with `joblib.load()`, run `pipeline.predict()` to generate 250 predicted `items_sold` values.
4. For each store, select the promotion with the highest predicted value as the recommendation.
5. Output the recommendation table to a dashboard or email digest for the marketing team.

**Monitoring for Model Degradation:**

- **Prediction Monitoring (Online):** Log each monthly prediction. Once actuals arrive (end of month), compute RMSE and MAE for that month's cohort. Plot a rolling 3-month RMSE trend. A statistically significant upward trend triggers a retraining alert.

- **Data Drift Detection:** Monthly, compute the distribution of key input features (e.g., `competition_density`, `store_size` mix, promotion frequency) and compare to the training distribution using Population Stability Index (PSI) or KL divergence. If PSI > 0.2 for any critical feature, flag a potential distribution shift even before prediction errors accumulate.

- **Concept Drift Triggers:** Business events that change the relationship between features and target — a new competitor entering the market, a change in promotion mechanics, post-pandemic consumer behaviour shift — should trigger an immediate retraining review, not just metric monitoring.

- **Retraining Policy:** Retrain every 6 months on a rolling window of the most recent 24 months of data. Use walk-forward cross-validation during retraining to confirm the new model outperforms the incumbent on held-out months before deployment. Maintain the previous model version for rapid rollback if the new model underperforms in its first live month.
