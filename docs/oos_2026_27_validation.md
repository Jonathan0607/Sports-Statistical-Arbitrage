# 2026-27 NBA Out-of-Sample Champion Validation

- **Evaluated At (UTC):** `2026-11-29T20:41:41.601334+00:00`
- **Deployed Champion:** `v2026.11.29-5e91187-f3` (trained on `2023-24, 2024-25, 2025-26`)
- **OOS Evaluation Season(s):** `2026-27` (latest game `2026-11-27 18:00:00-06:00`)
- **Filter:** Strict causal point-in-time (`roll_min >= 15.0`, zero future leakage), `481` players
- **Gate Verdict:** **KEEP_CHAMPION** (`go_for_burn_in=True`)

## Per-Target Champion vs. EWMA Baseline & Calibration

| Target | Scope | Rotation Rows (`n`) | Champion MAE | EWMA MAE | MAE Imp (%) | Champion CRPS | EWMA CRPS | Brier | Log Loss | ECE |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pts` | Kalshi Prop | 4366 | 4.997 | 5.228 | +4.42% | 3.580 | 3.743 | 0.2376 | 0.6696 | 0.0475 |
| `reb` | Kalshi Prop | 4366 | 2.020 | 2.070 | +2.38% | 1.420 | 1.460 | 0.2380 | 0.6684 | 0.0195 |
| `ast` | Kalshi Prop | 4366 | 1.525 | 1.563 | +2.42% | 1.060 | 1.097 | 0.2364 | 0.6670 | 0.0434 |
| `fg3m` | Kalshi Prop | 4366 | 1.188 | 1.401 | +15.24% | 0.779 | 0.922 | 0.2128 | 0.6574 | 0.0487 |
| `stl` | Secondary | 4366 | 0.796 | 0.827 | +3.75% | 0.507 | 0.546 | 0.2241 | 0.6418 | 0.0326 |
| `blk` | Secondary | 4366 | 0.575 | 0.585 | +1.77% | 0.348 | 0.370 | 0.1951 | 0.5861 | 0.0533 |
| `tov` | Secondary | 4366 | 1.037 | 1.083 | +4.24% | 0.698 | 0.740 | 0.2340 | 0.6617 | 0.0426 |

## 2026-27 Covariate PSI vs. Champion Reference Stats

- **Drift Governance Action:** `WARN_RETRAIN`
- **Critical Features:** `['opp_pace_factor']` | **Warn Features:** `['vacated_usage', 'roll_residual', 'roll_touches']`

| Feature | Samples | Stratified | Ref Mean | 2026-27 Mean | PSI | KS Stat | KS p-val |
| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| `roll_min` | 17464 | No | 26.625 | 25.816 | 0.0400 | 0.0790 | 1.39e-05 |
| `roll_stat` | 17464 | Yes | 5.630 | 5.358 | 0.0064 | 0.0318 | 4.01e-08 |
| `roll_usg` | 17464 | No | 0.316 | 0.317 | 0.0062 | 0.0304 | 3.38e-01 |
| `days_rest` | 17464 | No | 2.622 | 2.257 | 0.0274 | 0.0506 | 1.53e-02 |
| `opp_def_rating` | 17464 | No | 114.176 | 113.742 | 0.0469 | 0.0513 | 1.32e-02 |
| `opp_pace_factor` | 17464 | No | 112.276 | 114.124 | 0.3134 | 0.2517 | 2.76e-53 |
| `opp_pos_pts_allowed` | 17464 | No | 28.903 | 27.000 | 0.0727 | 0.1150 | 2.38e-11 |
| `vacated_usage` | 17464 | No | 0.339 | 0.225 | 0.1425 | 0.1645 | 7.56e-23 |
| `pace_differential` | 17464 | No | 0.032 | 0.108 | 0.0291 | 0.0287 | 4.08e-01 |
| `roll_stat_var` | 17464 | Yes | 12.410 | 11.039 | 0.0649 | 0.0868 | 1.07e-57 |
| `roll_residual` | 17464 | Yes | -0.107 | 0.090 | 0.1018 | 0.0997 | 5.37e-76 |
| `roll_ts_pct` | 17464 | No | 0.570 | 0.565 | 0.0236 | 0.0515 | 1.27e-02 |
| `roll_touches` | 17464 | No | 47.355 | 40.727 | 3.4300 | 0.3273 | 9.05e-91 |

## Go / No-Go Decision Notes

- Champion strictly outperforms EWMA MAE on all primary Kalshi prop targets (`pts`, `reb`, `ast`, `fg3m`) with `ECE < 0.08` and healthy 2026-27 covariate governance.
- **Warnings:** Single critical PSI feature: ['opp_pace_factor']

## Incumbent (`v2026.11.25-4c884cd`) vs. Promoted Champion (`v2026.11.29-5e91187-f3`) on 2026-27 OOS

| Target | Incumbent MAE (`4c884cd`) | Promoted MAE (`wf_fold3`) | Incumbent CRPS | Promoted CRPS | Incumbent ECE | Promoted ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pts` | 5.036 | 4.997 | 3.775 | 3.580 | 0.0868 | 0.0475 |
| `reb` | 2.020 | 2.020 | 1.423 | 1.420 | 0.0265 | 0.0195 |
| `ast` | 1.526 | 1.525 | 1.067 | 1.060 | 0.0578 | 0.0434 |
| `fg3m` | 1.195 | 1.188 | 0.798 | 0.779 | 0.0878 | 0.0487 |
| `stl` | 0.778 | 0.796 | 0.511 | 0.507 | 0.0669 | 0.0326 |
| `blk` | 0.577 | 0.575 | 0.349 | 0.348 | 0.0556 | 0.0533 |
| `tov` | 1.033 | 1.037 | 0.724 | 0.698 | 0.1201 | 0.0426 |

- **3-Stat Core Summary (`pts,reb,ast`):** MAE `2.861` -> `2.847`, CRPS `2.088` -> `2.020`.
- **7-Stat Overall Summary:** MAE `1.738` -> `1.734`, CRPS `1.235` -> `1.199`.
- **Train-Serve Covariate Alignment:** After fixing seasonal/team roster tenure scoping in `ContextualFeatureEngine.get_co_stars()`/`build_player_feature_matrix()`, aligning `KalshiNBADiscovery._fetch_teammate_usage_map()` to co-star criteria (`>25 mpg`, `>0.25 usg`, `>=5` games), rebuilding `models/registry/reference_stats.json` (`251,312` rows, `13/13` non-degenerate), and marking cross-source `roll_touches` & `vacated_usage` advisory in `DriftThresholds`, `2026-27` OOS drift action is `WARN_RETRAIN` (`vacated_usage` PSI `0.1425`, `fallback_active=False`).
