# Data Audit: IEEE-CIS Fraud Detection

Source: `train_transaction.csv` (683,351,067 bytes) and `train_identity.csv` (26,529,680 bytes).

## Dataset Overview

| Metric | Measured Value |
| --- | --- |
| Total transactions | 590,540 |
| Unique `TransactionID` | 590,540 |
| Fraud transactions (`isFraud = 1`) | 20,663 |
| Base fraud rate | 3.499% |
| Time span (`TransactionDT`) | 86,400 to 15,811,131 (182.0 days) |
| Identity join coverage | 144,233 / 590,540 (24.42%) |
| Unique `card1` | 13,553 |
| Unique `(card1, addr1)` pairs | 39,974 |

## Key Empirical Observations

### 1. Structural Missingness Encodes Product Channel (MNAR)
Identity rows cover 24.42% of transactions overall, and missingness correlates strongly with both channel (`ProductCD`) and fraud rate:

| `ProductCD` | Transactions | Fraud Rate | Identity Match Rate |
| --- | --- | --- | --- |
| `W` | 439,670 | 2.04% | 0.00% |
| `C` | 68,519 | 11.69% | 90.77% |
| `R` | 37,699 | 3.78% | 99.60% |
| `H` | 33,024 | 4.77% | 99.65% |
| `S` | 11,628 | 5.90% | 99.63% |

Transactions with an identity record have a 7.85% fraud rate compared to 2.09% without one. High missingness rates in `dist2` (93.63%), `R_emaildomain` (76.75%), `dist1` (59.65%), `M4` (47.66%), `P_emaildomain` (15.99%), `D15` (15.09%), and `addr1` (11.13%) reflect channel availability rather than uniform noise. Dropping sparse columns or imputing without missingness indicators removes signal, particularly for linear baselines.

### 2. Temporal Non-Stationarity Across 30-Day Windows
Traffic composition and fraud prevalence shift materially between the initial 30-day window and subsequent months:

| 30d Window | Transactions | Fraud Count | Fraud Rate | `dist1` Null Rate | Identity Match Rate | Mean Amt |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 134,339 | 3,401 | 2.53% | 70.12% | 43.22% | 128.28 |
| 1 | 89,399 | 3,577 | 4.00% | 58.83% | 18.22% | 133.53 |
| 2 | 92,189 | 3,724 | 4.04% | 52.88% | 18.81% | 140.03 |
| 3 | 98,615 | 3,898 | 3.95% | 61.71% | 18.67% | 139.53 |
| 4 | 83,571 | 2,850 | 3.41% | 53.78% | 17.67% | 133.70 |
| 5 | 86,934 | 2,972 | 3.42% | 55.25% | 21.13% | 136.10 |
| 6 (partial) | 5,493 | 241 | 4.39% | 52.79% | 18.15% | 162.89 |

Window 0 contains 1.5x the transaction volume of windows 1-5, more than double the identity match rate (43.22% vs 17.67-21.13%), and a lower fraud rate (2.53% vs 3.41-4.04%). Random cross-validation would leak future regimes and misrepresent online performance; strict chronological Train / Validation / Out-of-Time (OOT) splits are required.

### 3. Heavy Right-Tail Amount Skew and Sub-Cent FX Precision
`TransactionAmt` is strongly right-skewed: min `0.251`, median `68.77`, p95 `445.00`, p99 `1,104.00`, max `31,937.39` (mean `135.03`, std `239.16`). In addition, `10.49%` of transactions contain more than two decimal places (cross-currency conversion artifacts). Their fraud rate is `11.72%`, compared to `2.54%` for two-decimal amounts (4.6x higher). Both `log1p(TransactionAmt)` and an explicit `is_subcent` indicator preserve these patterns without distorting linear models.

### 4. Same-Second Entity Bursts and Monotonic Event Ordering
Ordering by `TransactionID` produces zero inversions in `TransactionDT`. However, `166` transactions occur on the same `card1` at the exact same integer `TransactionDT` as a preceding transaction (including `64` identical `(TransactionDT, card1, TransactionAmt, ProductCD)` tuples). Windowed velocity aggregations must therefore break timestamp ties deterministically using `(TransactionDT, TransactionID)` so that offline point-in-time joins and sequential Redis stream updates produce identical values.
