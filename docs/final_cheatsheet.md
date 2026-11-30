# Final model cheat sheet (M_big2)

## What it is

The **same design as v3**, with a bigger network and more training data. Same steps, same loss, same two vectors,
same tests. All numbers below are **2022 validation** (6 seeds) unless marked otherwise; the 2025 comparison has not
been run yet.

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

## The 16 checks (same as v3)

| Check | Plain question | Pass line | v3 | Final | |
| --- | --- | --- | ---: | ---: | :---: |
| S1 | Totals readable from amount vector? (R²) | ≥ 0.85 | 0.916 | 0.906 | ✅ |
| S2 | Timing kept out of amount vector? | ≤ 0.05 | 0.014 | 0.004 | ✅ |
| S3 | Timing vector knows *when*, beyond totals? | ≥ 0.50 | 0.627 | 0.599 | ✅ |
| S4 | Timing vector avoids copying the totals? | ≤ 0.38 | 0.285 | 0.243 | ✅ |
| S5a | Decoder uses amount vector? (error with another day's) | ≥ 2 × own | 3.48 (own 0.55) | 4.01 (own 0.31) | ✅ |
| S5b | Decoder uses timing vector? | ≥ 2 × own | 2.18 | 3.06 | ✅ |
| S6a | Amount vector ignores a shift? | ≤ ¼ of timing's move | 0.019 | 0.015 | ✅ |
| S6b | Amount vector ignores a block swap? | ≤ ¼ of timing's move | 0.029 | 0.025 | ✅ |
| P1 | Two ensembles find the same groups? (ARI) | ≥ 0.30 | 0.384 | 0.364 | ✅ |
| P2 | Ensembles steadier than single models? | ≥ 1.5 × single | 0.384 | 0.364 | ✅ |
| P3a | Ensemble A splits same-total days by rhythm? (sleep-midpoint ratio) | ≥ 1.5 | 1.93 | 1.56 | ✅ barely |
| P3b | Same, ensemble B | ≥ 1.5 | 2.19 | **1.47** | ❌ |
| P4 | Group splits follow timing? (AUC) | ≥ 0.58 | 0.611 | 0.591 | ✅ barely |
| P5 | As steady as hand-built features? | ≥ 0.82 | 0.384 | 0.364 | ❌ (both) |
| R1 | Realistic activity changes per day? (real 14.8) | within 20% | 12.6 | 13.5 | ✅ |
| R2 | Duration error, budgeted (minutes) | ≤ 0.6 × argmax | 9.9 | 7.3 | ✅ |
| | **Checks met** | | **15 / 16** | **14 / 16** | |

## Headline numbers 

| | v3 | Final | Change |
| --- | ---: | ---: | --- |
| Rebuild error (cross-entropy) | 0.546 | **0.311** | 43% lower |
| Macro-F1, budgeted | 0.60 | **0.76** | |
| Meals placed within 15 min (F1) | 0.49 | **0.81** | short activities fixed |
| Activity changes per day, budgeted (real 14.8) | 12.6 | **13.5** | |
| Activity changes per day, most-likely (real 14.8) | 5.8 | **9.7** | less smooth even without budgeting |
| Duration error (minutes) | 9.9 | **7.3** | |
| Ensemble group agreement (ARI) | 0.38 | 0.36 | same |
| Early-to-late axis agreement (Spearman ρ) | 0.90 (9 v3-size models) | 0.78 | less reproducible |
| Sleep-midpoint ratio (P3) | about 2.0 | about 1.5 | weaker |

## The story in four lines

1. A bigger network and three years of data **rebuild days far better**: meals and short activities come back.
2. The **separation stays clean**, or gets cleaner: no timing in the amount vector, and the decoder relies on both vectors more.
3. **Groups are as reproducible as before** (about 0.36), still far below hand-built features (0.82): the continuum, again.
4. **Trade-off:** the larger model's groups and main timing axis follow **sleep timing less directly** than v3's (P3 1.5 vs 2.0; ρ 0.78 vs 0.90).

## Honest caveats

- 2023 and 2024 were **test years** for v1 and v2; they became training data only after those tests.
- 2025 was already used once (v3), so the final model's 2025 result will be a **second evaluation**, not a fresh test.
- Part of the more-data gain may come from **more training steps**; training 2× longer on 2022 alone helped much less.
- Unweighted; days, not people.

## Units (same as before)

R² and R² gain: 0 to 1, share explained. Movement: 1.0 = gap between two random days. ARI: 0 = chance, 1 = identical.
AUC: 0.5 = coin flip. Ratio: 1 = no difference. Cross-entropy and minutes: lower is better.

Sources: `docs/v3_mbig2_final_val.md`, `docs/v3_final_val.md`, `docs/v3_final_ensembles.md`,
`docs/v3_round5_results.md`, `docs/method_final_draft.md`, `docs/results_draft.md`.
