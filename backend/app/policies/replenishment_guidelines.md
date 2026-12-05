# Replenishment Guidelines

## Local demand events
Branch staff log local demand drivers such as festival sales, marathons, corporate gifting drives, or college fairs with an expected uplift percentage (1% to 200%). Forecasting models multiply base seasonal demand by `(1 + total_uplift_pct / 100)`.

## Days of cover and risk tiers
Shortages are prioritized by net deficit and days of cover (`available_stock / avg_daily_forecast`). Under 3 days of cover is classified as Critical stockout risk; 3 to 7 days of cover is Elevated risk.

## Reviewing proposals
Each proposal states the SKU, origin (`from_branch` or `Vendor`), destination (`to_branch`), exact quantity, policy basis, and demand rationale. Operations Managers should verify local event uplifts and forecast accuracy metrics (MAE/WAPE) before approving.

## Customer data privacy
Reports, audit exports, and AI assistant answers must never disclose customer names, phone numbers, email addresses, or personal identifiers. Output guardrails mask email and phone patterns automatically.
