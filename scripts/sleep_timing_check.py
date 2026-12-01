"""Why do the final model's groups follow sleep timing less than v3's? Two direct checks (2022 validation only).

Usage:
    OMP_NUM_THREADS=1 python scripts/sleep_timing_check.py

Test 1: how much of each model's timing vector is explained by sleep timing versus other timing. A ridge regression
predicts the (standardized) timing means from hand-built features, fitted on 2022 training days and scored on 2022
validation days as the share of total variance explained (R²). Feature sets: sleep timing (sleep's centre, first
start, last end, number of blocks), other timing (the same features for every other activity, plus the number of
activity changes), and both. Six models per version.

Test 2: remove the non-sleep timing from the final model's ensemble timing vectors (subtract a ridge prediction from
the other-timing features, fitted on training days), re-run k-means (k = 6) and recompute the P3 sleep-midpoint
ratio on the same validation pairs. If the extra non-sleep detail is what pulls the groups away from sleep timing,
the ratio should rise toward v3's. v3 is put through the same procedure as a control.

Exploratory: development data only, not a held-out test. Writes docs/sleep_timing_check.md.
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_v3_final import MODEL_SETS, midpoint_ratio, sleep_midpoint_hours  # noqa: E402
from src.baselines.features import TimingFeaturizer  # noqa: E402
from src.data.rasterize import category_counts  # noqa: E402
from src.evaluation import v3_metrics as M  # noqa: E402
from src.evaluation.timing_checks import matched_totals_pairs  # noqa: E402
from src.models.train import load_checkpoint, posterior_means  # noqa: E402

K = 6
ENS = {"A": (42, 43, 44), "B": (45, 46, 47)}


def variance_explained(X_tr, Y_tr, X_va, Y_va) -> float:
    """Share of the total variance of Y (all columns together) on validation days explained by a ridge fit."""
    sx = StandardScaler().fit(X_tr)
    sy = StandardScaler().fit(Y_tr)
    model = Ridge(alpha=1.0).fit(sx.transform(X_tr), sy.transform(Y_tr))
    Yv = sy.transform(Y_va)
    pred = model.predict(sx.transform(X_va))
    return float(1 - ((Yv - pred) ** 2).sum() / ((Yv - Yv.mean(0)) ** 2).sum())


def residualize(R_tr, R_va, X_tr, X_va):
    sx = StandardScaler().fit(X_tr)
    model = Ridge(alpha=1.0).fit(sx.transform(X_tr), R_tr)
    return R_tr - model.predict(sx.transform(X_tr)), R_va - model.predict(sx.transform(X_va))


def main() -> None:
    torch.set_num_threads(1)
    z = np.load(ROOT / "data/processed/2022/sequences.npz")
    cats = [str(c) for c in z["categories"]]
    seq = z["seq"].astype(np.int64)
    tr, va = z["split"] == "train", z["split"] == "val"
    tf = TimingFeaturizer(cats, z["clock_features"]).fit(seq[tr])
    X, names = tf.transform(seq), tf.names_
    sleep_cols = [i for i, n in enumerate(names) if n.endswith("_sleep") and not n.startswith("present")]
    other_cols = [i for i, n in enumerate(names) if not n.endswith("_sleep")]
    print("sleep features:", [names[i] for i in sleep_cols], "| other features:", len(other_cols), flush=True)

    sv = seq[va]
    pairs60 = matched_totals_pairs(category_counts(sv, len(cats)), 60, 5)
    mid = sleep_midpoint_hours(sv, cats.index("sleep"))

    emb = {}
    for version in ("v3", "m_big2"):
        for s, pat in MODEL_SETS[version].items():
            run = Path(sorted(glob.glob(str(ROOT / pat)))[-1])
            emb[(version, s)] = posterior_means(load_checkpoint(run / "best.pt")[0], torch.from_numpy(seq).long())["timing_mu"]
            print(f"encoded {version} seed {s}", flush=True)

    # Test 1
    t1 = {}
    for version in ("v3", "m_big2"):
        rows = []
        for s in MODEL_SETS[version]:
            Z = emb[(version, s)]
            r = {k: variance_explained(X[tr][:, c], Z[tr], X[va][:, c], Z[va])
                 for k, c in (("sleep", sleep_cols), ("other", other_cols), ("all", sleep_cols + other_cols))}
            rows.append(r)
        t1[version] = {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))) for k in rows[0]}
        print(version, t1[version], flush=True)

    # Test 2
    t2 = {}
    for version in ("v3", "m_big2"):
        for name, seeds in ENS.items():
            R = np.hstack([emb[(version, s)] for s in seeds])
            raw = M.kmeans_labels(R[tr], R[va], K, 0, scale=False)
            Rr_tr, Rr_va = residualize(R[tr], R[va], X[tr][:, other_cols], X[va][:, other_cols])
            res = M.kmeans_labels(Rr_tr, Rr_va, K, 0, scale=False)
            t2[(version, name)] = (midpoint_ratio(raw, pairs60, mid)["ratio"], midpoint_ratio(res, pairs60, mid)["ratio"])
            print(version, name, t2[(version, name)], flush=True)

    label = {"v3": "v3", "m_big2": "Final model"}
    lines = ["# Why the final model's groups follow sleep timing less directly (2022 validation, exploratory)", "",
             "Generated by `scripts/sleep_timing_check.py`. Six models per version; ridge fits on 2022 training days,",
             "scores on the 1,627 validation days. Not a held-out result.", "",
             "## Test 1: share of the timing vector explained by each kind of timing (R², mean ± SD over six models)", "",
             "| Version | Sleep timing | Other timing | Both | Sleep share of 'both' |", "| --- | ---: | ---: | ---: | ---: |"]
    for v in ("v3", "m_big2"):
        a = t1[v]
        lines.append(f"| {label[v]} | {a['sleep'][0]:.3f} ± {a['sleep'][1]:.3f} | {a['other'][0]:.3f} ± {a['other'][1]:.3f} | "
                     f"{a['all'][0]:.3f} ± {a['all'][1]:.3f} | {a['sleep'][0] / a['all'][0]:.0%} |")
    lines += ["", "## Test 2: sleep-midpoint ratio before and after removing non-sleep timing from the ensembles", "",
              "| Version | Ensemble | Ratio, as is | Ratio, non-sleep timing removed |", "| --- | --- | ---: | ---: |"]
    for (v, n), (a, b) in t2.items():
        lines.append(f"| {label[v]} | {n} | {a:.2f} | {b:.2f} |")
    (ROOT / "docs/sleep_timing_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
