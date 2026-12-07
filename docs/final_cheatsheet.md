# Final model cheat sheet (M_big2)

## What it is

The **same design as v3**, with a bigger network and more training data. Same steps, same loss, same two vectors,
same tests. Choices were made on **2022 validation**; final results are the **2025 test** (6 seeds), a second
evaluation of 2025 (v3 was tested on it first). Prediction written beforehand: 14 of 16. Result: **12 of 16**.

## The model, step by step

```
288 ids → embed (32) + clock (2) = 34 per slot
        → 2-layer bidirectional GRU, 192 per direction = 384 per slot
        → average over the 288 slots = one 384-number summary
        → 4 linear layers: mean + spread for amount (8) and timing (16)
        → training: sample (mean + spread × noise); after training: use the means
        → decoder, per slot: 24 vector numbers + 16 clock numbers = 40
        → 256 → 256 → 256 → 13 probabilities
        → budgeted decoding → rebuilt day
amount head (training only): amount vector 8 → 32 → 13 activity shares
```

| Part | v3 | Final model |
| --- | --- | --- |
| Activity embedding | 16 | **32** |
| GRU | 1 layer, 64 per direction (128 per slot) | **2 layers, 192 per direction (384 per slot)** |
| Day summary | 128 | **384** |
| Amount / timing vectors | 8 / 16 | 8 / 16 (same) |
| Clock features to decoder | 4 waves (8 numbers) | **8 waves (16 numbers)** |
| Decoder | 2 × 128 | **3 × 256** |
| Parameters | 62K | **1.09M** |
| Training data | 2022 train (6,509 days) | **2022 train + all of 2023 and 2024 (22,726 days)** |

**Unchanged:** the loss (rebuild + KL + 0.3 × pair rule + 1 × amount head), the rearranged pairs (shift 30 min to
2 h, or block swap), budgeted decoding, 3-model ensembles, Adam with learning rate 0.001, batch 32, 40 epochs,
3-epoch KL warmup, best checkpoint kept, seeds 42-47.

## Why each choice (2022 validation, 3 seeds each)

| Tried | Result | Decision |
| --- | --- | --- |
| Wider GRU (64 → 128) | biggest single gain (0.540 → 0.475) | keep |
| 2 GRU layers | helps (0.494) | keep |
| Embedding 32, decoder 3 × 256, 8 clock waves | each small alone; the combination beats any single change | keep all |
| GRU 192 vs 256 per direction | 0.385 vs 0.384: no gain past about 1M | **192** |
| 80 epochs instead of 40 | 0.372, nearly flat by the end | not the main lever |
| GRU decoder (reads in order) | no gain (0.395), leans less on the vectors | reject |
| Bigger vectors (timing 32, amount 12) | small gain, messier separation (leakage up to 0.071) | keep 8 + 16 |
| **More data (2022 + 2023 + 2024)** | **0.385 → 0.314, biggest gain, separation clean** | **keep** |
| 1.8M model on the same 3 years (M_big3) | about 0.32, under 1% better | keep 1.09M |

## The 16 checks on the 2025 test (same checks and pass lines as v3)

| Check | Plain question | Pass line | v3, 2025 | **Final, 2025** | | Final, 2022 val. |
| --- | --- | --- | ---: | ---: | :---: | ---: |
| S1 | Totals readable from amount vector? (R²) | ≥ 0.85 | 0.923 | **0.911** | ✅ | 0.906 |
| S2 | Timing kept out of amount vector? | ≤ 0.05 | 0.015 | **0.008** | ✅ | 0.004 |
| S3 | Timing vector knows *when*, beyond totals? | ≥ 0.50 | 0.618 | **0.598** | ✅ | 0.599 |
| S4 | Timing vector avoids copying the totals? | ≤ 0.38 (half of clock features) | 0.279 | **0.235** | ✅ | 0.243 |
| S5a | Decoder uses amount vector? (error with another day's) | ≥ 2 × own | 3.43 (own 0.57) | **3.94** (own 0.33) | ✅ | 4.01 (own 0.31) |
| S5b | Decoder uses timing vector? | ≥ 2 × own | 2.30 | **3.19** | ✅ | 3.06 |
| S6a | Amount vector ignores a shift? | ≤ ¼ of timing's move | 0.019 (timing 0.36) | **0.016** (timing 0.41) | ✅ | 0.015 |
| S6b | Amount vector ignores a block swap? | ≤ ¼ of timing's move | 0.029 (timing 0.28) | **0.026** (timing 0.42) | ✅ | 0.025 |
| P1 | Two ensembles find the same groups? (ARI) | ≥ 0.30 | 0.360 | **0.415** | ✅ | 0.364 |
| P2 | Ensembles steadier than single models? | ≥ 1.5 × single | 0.360 (single 0.18) | **0.415** (single 0.14) | ✅ | 0.364 |
| P3a | Ensemble A splits same-total days by sleep timing? (ratio) | ≥ 1.5 | 2.00 | **1.47** | ❌ | 1.56 |
| P3b | Same, ensemble B | ≥ 1.5 | 1.95 | **1.36** | ❌ | 1.47 |
| P4 | Group splits follow timing in general? (AUC) | ≥ 0.58 | 0.589 | **0.575** | ❌ | 0.591 |
| P5 | As steady as hand-built features? | ≥ 0.82 | 0.360 | **0.415** | ❌ (both) | 0.364 |
| R1 | Realistic activity changes per day? (real 15.1) | within 20% | 12.8 | **13.7** | ✅ | 13.5 |
| R2 | Duration error, budgeted (minutes) | ≤ 0.6 × argmax | 10.3 | **7.6** | ✅ | 7.3 |
| | **Checks met** | | **15 / 16** | **12 / 16** | | 14 / 16 |

The four misses: P3a, P3b and P4 are about groups following timing (mostly sleep timing); P5 failed for every version.
P3a and P4 were the two checks named as borderline before the test.

## Headline numbers (2025 test, v3 vs final)

| | v3 | Final | Change |
| --- | ---: | ---: | --- |
| Rebuild error (cross-entropy) | 0.567 | **0.327** | 42% lower |
| Typical probability on the right activity (e^−CE) | about 57% | **about 72%** | |
| Macro-F1, budgeted | 0.59 | **0.76** | |
| Meals placed within 15 min (F1) | 0.48 | **0.80** | short activities fixed |
| Duration error (minutes) | 10.3 | **7.6** | |
| Activity changes per day, budgeted (real 15.1) | 12.8 | **13.7** | |
| Activity changes per day, most-likely (real 15.1) | 5.8 | **9.7** | less smooth even without budgeting |
| Ensemble group agreement (ARI) | 0.360 | **0.415** | more reproducible |
| Sleep-midpoint ratio (P3, ensembles A / B) | 2.00 / 1.95 | 1.47 / 1.36 | weaker; hand-built 1.28 |
| Early-to-late axis agreement (Spearman ρ) | 0.90 (9 v3-size models, val.) | **0.80** (66% same third, κ 0.49) | less reproducible than v3-size, still strong |

## The story in four lines

1. A bigger network and three years of data **rebuild 2025 days far better** (error 0.57 → 0.33, meal F1 0.48 → 0.80).
2. The **separation stays clean** on 2025: almost no timing in the amount vector (0.008), and the decoder relies on both vectors more.
3. **Ensemble groups are a bit more reproducible** than v3's (ARI 0.42 vs 0.36), still far below hand-built features (0.82).
4. **Trade-off:** its groups follow **sleep timing less directly** (ratio about 1.4 vs 2.0), which cost 3 of its 4 missed checks.

## Honest caveats

- 2023 and 2024 were **test years** for v1 and v2; they became training data only after those tests.
- 2025 was already used once (v3), so the final model's 2025 result is a **second evaluation**, not a fresh test. The
  checks and the prediction (14 of 16) were written down and checksummed before it was run; the result was 12 of 16.
- Part of the more-data gain may come from **more training steps**; training 2× longer on 2022 alone helped much less.
- Unweighted; days, not people.

## Units (same as before)

R² and R² gain: 0 to 1, share explained. Movement: 1.0 = gap between two random days. ARI: 0 = chance, 1 = identical.
AUC: 0.5 = coin flip. Ratio: 1 = no difference. Cross-entropy and minutes: lower is better.

Sources: `docs/v3_mbig2_test_results.md`, `docs/v3_mbig2_final_test.md`, `docs/v3_final_test.md` (2025);
`docs/v3_mbig2_final_val.md`, `docs/v3_final_val.md`, `docs/v3_final_ensembles.md`,
`docs/v3_round5_results.md`, `docs/method_final_draft.md`, `docs/results_draft.md`.
