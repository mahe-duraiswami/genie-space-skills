# Churn Signals Reference

Behavioral and transactional signals correlated with subscriber churn, with suggested feature weights.

## High-Signal Features (strong churn correlation)

| Signal | Definition | Churn Lift |
|--------|-----------|------------|
| `days_since_last_login` | Days since last authenticated session | 3.2× at >30 days |
| `failed_payment_count_30d` | Payment failures in last 30 days | 4.1× at ≥2 failures |
| `cancellation_page_visits_7d` | Visits to cancel/manage subscription page | 5.8× |
| `support_tickets_churn_sentiment` | Support tickets with negative/cancel intent | 6.2× |
| `plan_downgrade_event` | Any plan downgrade in last 60 days | 2.9× |

## Medium-Signal Features

| Signal | Definition | Churn Lift |
|--------|-----------|------------|
| `feature_usage_pct_change_30d` | % change in core feature usage MoM | 2.1× at <-50% |
| `session_duration_trend` | 30-day rolling avg session duration change | 1.8× at <-40% |
| `nps_score` | Last NPS survey response | 2.3× at score ≤4 |
| `days_to_first_value` | Days from sign-up to first key action | 1.6× at >7 days |
| `referral_count` | Referrals sent (inverse signal) | 0.4× (protective) |

## Low-Signal / Contextual Features

| Signal | Notes |
|--------|-------|
| `plan_type` | Annual plans churn ~3× less than monthly |
| `acquisition_channel` | Paid social has 1.4× higher churn vs. organic |
| `tenure_days` | Churn peaks at days 7–14 (trial) and 90–120 (post-honeymoon) |
| `geography` | Market-specific baselines vary; normalize within region |

## Feature Construction Notes

- Compute trailing windows (7d, 14d, 30d, 60d) for all activity signals
- Use `DATEDIFF` from current date, not from subscription start
- Null-fill missing behavioral signals with median per plan cohort (not global median)
- Log-transform heavily right-skewed count features before model training
