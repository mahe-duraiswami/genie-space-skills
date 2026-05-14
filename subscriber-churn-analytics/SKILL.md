---
name: subscriber-churn-analytics
description: Guides users through subscriber churn analysis on Databricks — identifying at-risk subscribers, calculating churn rates, building ML churn prediction models with MLflow, and generating actionable retention insights. Triggers on "churn", "subscriber retention", "cancellation analysis", "at-risk subscribers", "predict churn", "churn model", "retention analytics", "enrollment drop-off", "subscriber lifecycle".
---

# Subscriber Churn Analytics

End-to-end guidance for analyzing subscriber churn using Databricks, Delta Lake, and MLflow — from raw cancellation data to production-grade churn prediction and retention insights.

## Capabilities

- Calculate and trend churn rates (monthly, cohort, segment-level)
- Identify at-risk subscribers using behavioral signals
- Build and track churn prediction models with MLflow
- Generate retention recommendations backed by data
- Create Databricks AI/BI dashboards for churn monitoring
- Query Unity Catalog metric views for standardized KPIs

## Workflow

### Phase 1: Data Assessment
1. Locate subscription and cancellation tables in Unity Catalog
2. Validate schema — confirm event timestamps, subscriber IDs, plan types, cancellation reasons
3. Profile data: null rates, date ranges, volume by segment
4. Identify relevant behavioral features (logins, usage events, support tickets, payment failures)

### Phase 2: Churn Rate Calculation
1. Define churn for the business context (voluntary vs. involuntary, trial vs. paid)
2. Compute monthly churn rate: `churned / (active_start + new_subscribers)`
3. Segment by plan type, acquisition channel, tenure cohort, geography
4. Identify segments with churn rates > 2× baseline as priority targets

```sql
-- Monthly churn rate by plan type
SELECT
  DATE_TRUNC('month', event_date)   AS month,
  plan_type,
  COUNT(DISTINCT CASE WHEN status = 'cancelled' THEN subscriber_id END)  AS churned,
  COUNT(DISTINCT subscriber_id)                                           AS active,
  ROUND(
    COUNT(DISTINCT CASE WHEN status = 'cancelled' THEN subscriber_id END)
    / COUNT(DISTINCT subscriber_id) * 100, 2
  )                                                                        AS churn_rate_pct
FROM subscriber_events
GROUP BY 1, 2
ORDER BY 1, 2;
```

### Phase 3: At-Risk Subscriber Identification
1. Define recency-frequency-engagement (RFE) features per subscriber
2. Flag subscribers with warning signals (see `references/churn-signals.md`)
3. Score subscribers using rule-based tiers (Low / Medium / High risk) as a baseline
4. Validate flags against known churned subscribers from prior periods

```python
# At-risk scoring — rule-based baseline
df = spark.sql("""
    SELECT
        subscriber_id,
        days_since_last_login,
        failed_payment_count_30d,
        support_tickets_30d,
        feature_usage_pct_change_30d,
        CASE
            WHEN days_since_last_login > 30
              OR failed_payment_count_30d >= 2   THEN 'HIGH'
            WHEN days_since_last_login > 14
              OR failed_payment_count_30d = 1
              OR feature_usage_pct_change_30d < -0.5 THEN 'MEDIUM'
            ELSE 'LOW'
        END AS churn_risk_tier
    FROM subscriber_features_gold
    WHERE subscription_status = 'active'
""")
df.write.format("delta").mode("overwrite").saveAsTable("aura.enrollment.churn_risk_scores")
```

### Phase 4: Churn Prediction Model (MLflow)
1. Build feature table from Phase 3 signals plus historical churn labels
2. Train a gradient boosted classifier (XGBoost / LightGBM recommended)
3. Log model, parameters, metrics, and feature importance to MLflow
4. Register model in Unity Catalog model registry
5. Deploy to a Databricks Model Serving endpoint for real-time scoring

```python
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, recall_score

mlflow.set_experiment("/Shared/churn-prediction")

with mlflow.start_run(run_name="churn_gbm_v1"):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

    model = GradientBoostingClassifier(n_estimators=200, max_depth=4, learning_rate=0.05)
    model.fit(X_train, y_train)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    mlflow.log_params(model.get_params())
    mlflow.log_metric("roc_auc",   roc_auc_score(y_test, y_pred_proba))
    mlflow.log_metric("precision", precision_score(y_test, y_pred_proba > 0.5))
    mlflow.log_metric("recall",    recall_score(y_test, y_pred_proba > 0.5))
    mlflow.sklearn.log_model(
        model,
        artifact_path="churn_model",
        registered_model_name="aura.enrollment.churn_classifier"
    )
```

### Phase 5: Retention Insights & Actions
1. Analyze top churn reasons from cancellation surveys / support tickets
2. Cross-reference churn risk scores with revenue impact per segment
3. Prioritize retention interventions by: `(churn_probability × LTV × reachability)`
4. Output a ranked action table to Delta for downstream campaign systems
5. Build an AI/BI dashboard for ongoing monitoring (see `references/dashboard-spec.md`)

## Resources

### References
- `references/churn-signals.md`: Behavioral signals and their churn correlation weights
- `references/feature-engineering.md`: Feature construction patterns for churn models
- `references/dashboard-spec.md`: Churn monitoring dashboard specification
- `references/retention-playbook.md`: Intervention templates by churn reason and risk tier

### Scripts
- `scripts/compute_churn_features.py`: Builds the subscriber feature table in Delta
- `scripts/score_at_risk_subscribers.py`: Batch scores active subscribers and writes results

## Examples

### Example: Calculate churn rate
User says: "What is our monthly churn rate broken down by plan type?"
Result: Runs the Phase 2 SQL, returns a segmented churn rate table, flags segments above threshold.

### Example: Identify at-risk subscribers
User says: "Find subscribers who are likely to cancel in the next 30 days"
Result: Applies Phase 3 at-risk scoring, writes `churn_risk_scores` Delta table, summarizes HIGH risk count.

### Example: Build a churn model
User says: "Build a churn prediction model and track it in MLflow"
Result: Walks through Phase 4 — feature prep, GBM training, MLflow logging, model registration in Unity Catalog.

### Example: Retention recommendations
User says: "What actions should we take to reduce subscriber churn?"
Result: Runs Phase 5 analysis — ranks segments by revenue at risk, maps to retention playbook interventions.
