# Final model (M_big2) on ATUS 2025: second evaluation

Run once on 2026-11-30 under `docs/preregistration_v3_final.md` (locked in
`docs/locks/preregistration_v3_final_2025_lock.sha256`; all 12 checksums verified before the run). A first attempt
was stopped by a session restart before it wrote any result, and was rerun unchanged. Full output:
`docs/v3_mbig2_final_test.md`, `outputs/v3/mbig2_final_test/`. 6,146 diaries, unweighted, no October data.
**This is a second evaluation of 2025** (v3 was tested on it first), not a fresh held-out test.

## Checks: 12 of 16 met (prediction was 14 of 16)

| # | Check | v3, 2025 | Final, 2022 val. | **Final, 2025** | Pass line | Met |
| --- | --- | ---: | ---: | ---: | ---: | :---: |
| S1 | Totals from amount vector (R²) | 0.923 | 0.906 | **0.911** | ≥ 0.85 | yes |
| S2 | Timing in amount vector | 0.015 | 0.004 | **0.008** | ≤ 0.05 | yes |
| S3 | Timing beyond totals | 0.618 | 0.599 | **0.598** | ≥ 0.50 | yes |
| S4 | Totals in timing vector | 0.279 | 0.243 | **0.235** | ≤ 0.380 | yes |
| S5a | Error with another day's amount vector | 3.43 | 4.01 | **3.94** (own 0.33) | ≥ 2 × own | yes |
| S5b | Error with another day's timing vector | 2.30 | 3.06 | **3.19** | ≥ 2 × own | yes |
| S6a | Amount movement under shift | 0.019 | 0.015 | **0.016** | ≤ ¼ timing | yes |
| S6b | Amount movement under swap | 0.029 | 0.025 | **0.026** | ≤ ¼ timing | yes |
| P1 | Ensemble A vs B ARI | 0.360 | 0.364 | **0.415** | ≥ 0.30 | yes |
| P2 | Ensembles beat single models | 0.360 | 0.364 | **0.415** (single 0.136) | ≥ 1.5 × single | yes |
| P3a | Sleep-midpoint ratio, ensemble A | 2.00 | 1.56 | **1.47** | ≥ 1.5 | **no** |
| P3b | Sleep-midpoint ratio, ensemble B | 1.95 | 1.47 | **1.36** | ≥ 1.5 | **no** |
| P4 | Group splits follow timing (AUC) | 0.589 | 0.591 | **0.575** | ≥ 0.58 | **no** |
| P5 | As reliable as hand-built features | 0.360 | 0.364 | **0.415** | ≥ 0.818 | **no** |
| R1 | Budgeted activity changes (true 15.1) | 12.8 | 13.5 | **13.7** | within 20% | yes |
| R2 | Budgeted duration error (min) | 10.3 | 7.3 | **7.6** | ≤ 0.6 × argmax | yes |

The two checks we named as borderline in advance (P3a, P4) both fell just under their lines.

## Pre-registered comparison with v3 on 2025

| Question | Rule | Result |
| --- | --- | --- |
| Reconstructs days better than v3? | CE < 0.567, macro-F1 > 0.591, duration error < 10.3 | **Yes**: CE 0.327, macro-F1 0.755, duration error 7.6 min |
| Keeps the separation? | S1-S6 all pass | **Yes** |
| Groups as reproducible as v3's? | ensemble ARI within 0.05 of 0.360 | **More reproducible**: 0.415 (0.055 above) |
| Sleep-midpoint ratios lower than v3's? (expected) | reported either way | **Yes**: 1.47 / 1.36 vs 2.00 / 1.95; hand-built features 1.28 |

Other reconstruction numbers on 2025: meal F1 within 15 minutes 0.795 (v3 0.475); most-likely decoding gives
9.7 activity changes per day (v3 about 5.8).

## Interpretation

- The 2022 validation results carried over to unseen 2025 data for reconstruction and separation, almost
  unchanged.
- The larger model rebuilds days far better than v3 and keeps the amount/timing separation clean.
- Its ensemble groups are somewhat more reproducible than v3's on 2025 (0.415 vs 0.360), though still far below
  hand-built features (0.818).
- Its groups follow sleep timing less directly than v3's, more so on 2025 than on validation; ensemble B's ratio
  (1.36) is close to the hand-built features' (1.28). The group-splits-follow-timing AUC also slipped just under
  its line. This is the trade-off reported on validation, slightly stronger on new data.
