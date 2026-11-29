# 2026-27 NBA Out-of-Sample Champion Validation

- **Evaluated At (UTC):** `2026-11-29T07:53:21.968785+00:00`
- **Deployed Champion:** `v2026.11.29-5e91187-f3` (trained on `2023-24, 2024-25, 2025-26`)
- **OOS Evaluation Season(s):** `2026-27` (latest game `2026-11-27 18:00:00-06:00`)
- **Filter:** Strict causal point-in-time (`roll_min >= 15.0`, zero future leakage), `481` players
- **Gate Verdict:** **RETRAIN_CHALLENGER** (`go_for_burn_in=False`)

## Per-Target Champion vs. EWMA Baseline & Calibration

| Target | Scope | Rotation Rows (`n`) | Champion MAE | EWMA MAE | MAE Imp (%) | Champion CRPS | EWMA CRPS | Brier | Log Loss | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pts` | Kalshi Prop | 4366 | 5.000 | 5.228 | +4.37% | 3.576 | 3.743 | 0.2363 | 0.6664 | 0.0394 |
| `reb` | Kalshi Prop | 4366 | 2.022 | 2.070 | +2.29% | 1.420 | 1.460 | 0.2378 | 0.6679 | 0.0168 |
| `ast` | Kalshi Prop | 4366 | 1.526 | 1.563 | +2.36% | 1.060 | 1.097 | 0.2362 | 0.6664 | 0.0414 |
| `fg3m` | Kalshi Prop | 4366 | 1.188 | 1.401 | +15.24% | 0.779 | 0.922 | 0.2128 | 0.6574 | 0.0487 |
| `stl` | Secondary | 4366 | 0.796 | 0.827 | +3.74% | 0.507 | 0.546 | 0.2241 | 0.6418 | 0.0328 |
| `blk` | Secondary | 4366 | 0.575 | 0.585 | +1.77% | 0.348 | 0.370 | 0.1951 | 0.5861 | 0.0533 |
| `tov` | Secondary | 4366 | 1.038 | 1.083 | +4.20% | 0.698 | 0.740 | 0.2339 | 0.6615 | 0.0416 |

## 2026-27 Covariate PSI vs. Champion Reference Stats

- **Drift Governance Action:** `CIRCUIT_BREAK_FALLBACK_EWMA`
- **Critical Features:** `['opp_pace_factor', 'vacated_usage', 'roll_touches']` | **Warn Features:** `['roll_residual']`

| Feature | Samples | Stratified | Ref Mean | 2026-27 Mean | PSI | KS Stat | KS p-val |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `roll_min` | 17464 | No | 26.878 | 25.816 | 0.0656 | 0.0875 | 9.50e-07 |
| `roll_stat` | 17464 | Yes | 5.582 | 5.358 | 0.0063 | 0.0277 | 3.10e-06 |
| `roll_usg` | 17464 | No | 0.314 | 0.317 | 0.0087 | 0.0265 | 5.12e-01 |
| `days_rest` | 17464 | No | 2.600 | 2.257 | 0.0291 | 0.0522 | 1.11e-02 |
| `opp_def_rating` | 17464 | No | 113.644 | 113.742 | 0.0441 | 0.0393 | 1.05e-01 |
| `opp_pace_factor` | 17464 | No | 111.784 | 114.124 | 0.4893 | 0.3277 | 5.69e-91 |
| `opp_pos_pts_allowed` | 17464 | No | 28.354 | 27.000 | 0.0449 | 0.0640 | 8.16e-04 |
| `vacated_usage` | 17464 | No | 1.419 | 0.573 | 2.2342 | 0.4088 | 2.00e-143 |
| `pace_differential` | 17464 | No | 0.023 | 0.108 | 0.0324 | 0.0399 | 9.51e-02 |
| `roll_stat_var` | 17464 | Yes | 12.767 | 11.039 | 0.0579 | 0.0798 | 9.03e-49 |
| `roll_residual` | 17464 | Yes | -0.124 | 0.090 | 0.1023 | 0.1122 | 2.94e-96 |
| `roll_ts_pct` | 17464 | No | 0.568 | 0.565 | 0.0250 | 0.0570 | 4.15e-03 |
| `roll_touches` | 17464 | No | 70.931 | 40.727 | 2.0357 | 0.4726 | 2.03e-194 |

## Go / No-Go Decision Notes

**Failures:**
- Covariate PSI critical features >= 2: ['opp_pace_factor', 'vacated_usage', 'roll_touches']

## Incumbent (`v2026.11.25-4c884cd`) vs. Promoted Champion (`v2026.11.29-5e91187-f3`) on 2026-27 OOS

| Target | Incumbent MAE (`4c884cd`) | Promoted MAE (`wf_fold3`) | Incumbent CRPS | Promoted CRPS | Incumbent ECE | Promoted ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pts` | 5.036 | 5.000 | 3.775 | 3.576 | 0.0868 | 0.0394 |
| `reb` | 2.020 | 2.022 | 1.423 | 1.420 | 0.0265 | 0.0168 |
| `ast` | 1.526 | 1.526 | 1.067 | 1.060 | 0.0578 | 0.0414 |
| `fg3m` | 1.195 | 1.188 | 0.798 | 0.779 | 0.0878 | 0.0487 |
| `stl` | 0.778 | 0.796 | 0.511 | 0.507 | 0.0669 | 0.0328 |
| `blk` | 0.577 | 0.575 | 0.349 | 0.348 | 0.0556 | 0.0533 |
| `tov` | 1.033 | 1.038 | 0.724 | 0.698 | 0.1201 | 0.0416 |

- **3-Stat Core Summary (`pts,reb,ast`):** MAE `2.861` -> `2.849`, CRPS `2.088` -> `2.019`, Brier `0.2416` -> `0.2368`.
- **7-Stat Overall Summary:** MAE `1.738` -> `1.735`, CRPS `1.235` -> `1.198`.
- **Cross-Regime Covariate Note:** 10/13 monitored features remain `HEALTHY` on `2026-27` (`PSI < 0.10`). The 3 flagged features reflect schema/era regime differences vs. `2023-25` reference (`roll_touches`: synthetic SQL proxy `70.9` vs. live Second Spectrum `40.7`; `vacated_usage`: historical multi-year `get_co_stars()` `1.42` vs. single-season `0.57`; `opp_pace_factor`: `+2.3` multi-year NBA scoring/pace inflation).
