# Separating Schedules (CSC 5666)

This was our final project for CSC 5666, and it's finished now.

The idea came from a simple question. If two people both sleep eight hours and work eight hours, are their days the same? Not really. One might work 9 to 5 and sleep at night, while the other works an evening shift and sleeps into the afternoon. Their activity totals match, but their schedules don't.

We built a variational autoencoder that splits each day into two parts: an amount vector (how much time went to each activity) and a timing vector (when those activities happened). To push the model toward that split, we trained it on pairs of days with the same activity totals but different arrangements. We used American Time Use Survey (ATUS) diaries from 2022 to 2025.

What we found, briefly: the separation held up on years the model never saw, and a larger model trained on more data rebuilt days much better. The timing vectors didn't form stable groups of days, though. A continuous early-to-late score worked much better, which suggests daily timing changes gradually instead of falling into clear types.

**The final paper will be added here after it's graded.**

Team: Braeden Alonge, Kevin Beltran, Nickaan Jahadi, Dakshesh Pasala.

## Where to look

If you just want the main pieces, start here:

| File | What it is |
| --- | --- |
| `src/models/vae.py` | The model itself: the encoder, the two vectors, and the decoder |
| `src/models/losses.py` | The training loss, including the pair rule and the amount head |
| `src/data/` | Turning raw ATUS files into 288 five-minute slots per day, plus the rearranged pairs |
| `scripts/evaluate_v3_final.py` | The 16 checks we used to test the model |
| `scripts/make_visuals.py` | Makes the figures in `visuals/` |
| `docs/v3_mbig2_test_results.md` | Results for the final model on 2025 |
| `docs/preregistration_v3_final.md` | What we predicted before running the final test |
| `docs/handoff.md` | A summary of the earlier versions (v1 to v3) and how to reproduce them |

We went through a few versions along the way. Their results are in `docs/` too: `checkpoint5_results.md` (v1 on 2023), `v2_test_results.md` (v2 on 2024), and `v3_test_results.md` (v3 on 2025).

## Running it

You'll need Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then download and prepare the data, and train:

```bash
python scripts/download_atus.py --years 2022 2023 2024 2025
python scripts/prepare_data.py --year 2022
python scripts/train_vae.py --config configs/vae_v3.yaml
```

The raw survey files aren't in the repo, so the download step comes first. If the BLS site blocks the download, you can put the files in `data/raw/<year>/` yourself and run `python scripts/download_atus.py --years <year> --register`.

To run the tests: `python -m pytest`.

## Layout

```text
configs/   settings for the data and each model version
src/       data preparation, the model, baselines, and evaluation code
scripts/   command-line entry points for everything above
tests/     checks on the data pipeline and the model
docs/      results, data reports, and the pre-registered test plans
visuals/   the figures from the paper
```
