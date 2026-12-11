# ADR 003: Capacity-Constrained Threshold Policy Over F1 Optimization

## Status
Accepted

## Context
Manual fraud investigation is bounded by analyst review capacity (`0.5%` of transaction volume at `$15` per alert). Choosing a classification cutoff via F1 ignores review queue limits and asymmetric dollar losses.

## Decision
Select the decision cutoff from validation score quantiles matching the `0.5%` alert capacity budget (`champion_capacity_threshold = 0.9725`), and track net economic savings (`0.80 * prevented_fraud_usd - 15 * alerts`).

## Consequences
- On OOT (`118,107` transactions), the policy triggers `443` alerts (`0.375%` rate, `92.33%` precision, `0.030%` FPR, `$22,818.01` net savings), remaining strictly within review capacity.
- By contrast, the validation F1-optimal cutoff (`0.2990`) triggers `3,186` alerts (`2.70%` rate, `5.4x` over queue capacity) with `1,413` false positives.
- Trade-off: A static validation threshold under-alerts if score distributions shift downward under chargeback label delay (`94` alerts under 14d naive delay), requiring periodic quantile recalibration.
