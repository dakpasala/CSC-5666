# Pre-registration: final model (M_big2) on ATUS 2025, second evaluation

Written 2026-11-30, before any final-model result on 2025 was computed. The project owner asked for the note to be
written and the evaluation run; the note and every file the evaluation depends on are checksummed in
`docs/locks/preregistration_v3_final_2025_lock.sha256` before scoring. Nothing below changes after the 2025
result is seen.

## What this test is, and what it is not

- **A second evaluation of 2025.** ATUS 2025 was used once already, to test v3 (`docs/v3_test_results.md`,
  15 of 16 checks met). Those v3 results were known while the final model was developed, so this is **not** a
  fresh held-out test. It is the only year the final model never saw in training, and the only year on which
  v3 and the final model can be compared on unseen data.
- **Data:** 6,146 ATUS 2025 diaries, none excluded, no October data (federal shutdown). Same preparation as
  every other year.
- **Final model:** M_big2, the v3 design with a larger network (32-dim embedding, 2-layer bidirectional GRU with
  192 units per direction, 3 × 256 decoder, 8 clock harmonics; 1.09M parameters) trained on the 2022 training
  split plus all of 2023 and 2024. Six models, seeds 42-47 (`outputs/v3/M_big2_s{42..47}-*`, best validation
  checkpoints), 40 epochs. Ensembles: A = 42-44, B = 45-47.
- **All choices were made on 2022 validation** (`docs/v3_round*_results.md`, `docs/v3_mbig2_final_val.md`).
  Probes, scalers, PCA and k-means centroids are fitted on 2022 training rows only.

## Checks and pass lines (unchanged from v3)

The same 16 checks, pass lines and code as the v3 test (`scripts/evaluate_v3_final.py`, `criteria()`), run with
`--model m_big2 --target test --confirm-preregistered`. Pass lines that are relative (S4, S5, S6, P2, R1, R2)
are computed from the final model's own 2025 values, exactly as for v3.

| # | Check | Pass line |
| --- | --- | --- |
| S1 | Totals readable from amount vector (R²) | ≥ 0.85 |
| S2 | Timing in amount vector (clock gain) | ≤ 0.05 |
| S3 | Timing beyond totals in timing vector | ≥ 0.50 |
| S4 | Totals in timing vector | ≤ 0.5 × engineered clock-only R² |
| S5a, S5b | Error with another diary's amount / timing vector | ≥ 2 × own error |
| S6a, S6b | Amount movement under shift / swap | ≤ 0.25 × timing movement |
| P1 | Ensemble A vs B ARI | ≥ 0.30 |
| P2 | Ensembles beat single models | ≥ 1.5 × mean single-model ARI |
| P3a, P3b | Sleep-midpoint ratio, ensembles A and B | ≥ 1.5 |
| P4 | Mean ensemble timing-split AUC | ≥ 0.58 |
| P5 | As reliable as engineered features | ≥ engineered k-means ARI |
| R1 | Budgeted activity changes per day | within 20% of true |
| R2 | Budgeted duration error | ≤ 0.6 × argmax error |

## Expected result (from 2022 validation)

On 2022 validation the final model met **14 of 16** (`docs/v3_mbig2_final_val.md`): P5 failed (as for v3) and
P3b failed narrowly (1.47). P3a (1.56) and P4 (0.591) passed narrowly, so either could flip on 2025.
**Prediction: 14 of 16, with P3b and P5 failing; P3a and P4 are the checks most likely to differ.**

## Comparison with v3 on 2025 (decided now)

v3's 2025 values (six models, `outputs/v3/final_test/per_model.csv`): reconstruction cross-entropy 0.567,
budgeted macro-F1 0.591, budgeted duration error 10.3 min, meal F1 within 15 minutes 0.475, ensemble ARI 0.360,
sleep-midpoint ratio 2.00 / 1.95.

We will say the final model **reconstructs days better than v3 on 2025** if all of these hold:
1. cross-entropy lower than 0.567;
2. budgeted macro-F1 higher than 0.591;
3. budgeted duration error lower than 10.3 minutes.

We will say it **keeps the separation** if S1-S6 all pass. We will say its **groups are as reproducible as
v3's** if its ensemble ARI is within 0.05 of v3's 0.360. We expect, and will report either way, that its
sleep-midpoint ratios are lower than v3's.

## Reporting

All 16 checks and the comparison above are reported whatever the outcome, alongside the 2022 validation values,
in `docs/v3_mbig2_final_test.md` and a short summary, labeled as a second evaluation of 2025. No setting, check,
pass line or model is changed after this note is locked.
