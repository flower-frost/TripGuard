# TripGuard Synthetic Benchmark Report

- **Seed**: `20261231`
- **Monte Carlo Samples**: `20,000` per scenario
- **Cohorts**: `4` Golden Cases + `400` Stress Scenarios (`synthetic=True`)
- **Max Mass Conservation Error**: `4.441e-16` (`< 1e-12`)
- **Max MC On-Time Error**: `0.008009` (`< 0.015`)
- **Max MC Strand Error**: `0.008550` (`< 0.015`)
- **Stress `kappa=0` Policy Flips**: `82/400`
- **Optimal DP Worse Than Best Static Baseline**: `0/400`

| Cohort | Model | Mean Loss (¥) | Mean On-Time | Brier ↓ | ECE₁₀ ↓ | Mean Saving vs Hold (¥) |
|---|---|---:|---:|---:|---:|---:|
| golden (4) | `naive_linear_sum` | 445.79 | 56.20% | 0.299629 | 0.201339 | — |
| golden (4) | `independent_kappa_0` | 535.64 | 53.05% | 0.211196 | 0.169396 | 641.39 |
| golden (4) | `hold_forever` | 1177.03 | 36.01% | 0.150051 | 0.001288 | 0.00 |
| golden (4) | `panic_rebook_now` | 941.80 | — | — | — | 235.23 |
| golden (4) | `fee_cliff_optimal_stopping` | 483.59 | 65.16% | 0.083787 | 0.000846 | 693.45 |
| stress (400) | `naive_linear_sum` | 349.80 | 67.24% | 0.322895 | 0.251280 | — |
| stress (400) | `independent_kappa_0` | 519.20 | 51.61% | 0.193170 | 0.095490 | 528.87 |
| stress (400) | `hold_forever` | 1048.07 | 42.11% | 0.162376 | 0.000204 | 0.00 |
| stress (400) | `panic_rebook_now` | 1027.61 | — | — | — | 20.46 |
| stress (400) | `fee_cliff_optimal_stopping` | 498.25 | 62.25% | 0.090742 | 0.000252 | 549.82 |
