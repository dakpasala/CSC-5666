"""Do groups get more reproducible if k-means runs on a UMAP map instead of the raw timing vectors? (2022 validation)

Usage:
    OMP_NUM_THREADS=1 python scripts/umap_groups_check.py

For the final model's two ensembles (A = seeds 42-44, B = 45-47; 48 concatenated timing means each), groups are
formed two ways: k-means (k = 6, 50 restarts) on the vectors as now, and k-means on a UMAP map fitted on 2022
training days (validation days placed with UMAP's transform). For each UMAP setting we report ensemble A vs B ARI,
the ARI between UMAP seeds for the same ensemble (UMAP's own randomness), the sleep-midpoint ratio (P3) and the
timing-split AUC (P4). The hand-built timing features go through the same UMAP + k-means as a control: if UMAP
raises their agreement too, a gain says more about UMAP than about the learned vectors.

Exploratory: 2022 development data only; nothing here changes the final model or its 2025 results.
Writes docs/umap_groups_check.md and outputs/v3/umap_groups_check.csv.
"""

from __future__ import annotations

import glob
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import umap
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_v3_final import MODEL_SETS, midpoint_ratio, sleep_midpoint_hours  # noqa: E402
from src.baselines.features import FeatureSet, TimingFeaturizer  # noqa: E402
from src.data.rasterize import category_counts  # noqa: E402
from src.evaluation import v3_metrics as M  # noqa: E402
from src.evaluation.timing_checks import matched_totals_pairs  # noqa: E402
from src.models.train import load_checkpoint, posterior_means  # noqa: E402

K = 6
ENS = {"A": (42, 43, 44), "B": (45, 46, 47)}
DIMS = (2, 5, 10)
UMAP_SEEDS = (0, 1, 2)


def umap_map(R_tr, R_va, dim, seed):
    u = umap.UMAP(n_components=dim, n_neighbors=30, min_dist=0.0, random_state=seed, compatibility_layout=True).fit(R_tr)
    return u.embedding_.astype(np.float64), u.transform(R_va).astype(np.float64)


def main() -> None:
    torch.set_num_threads(1)
    t0 = time.time()
    z = np.load(ROOT / "data/processed/2022/sequences.npz")
    cats, clock = [str(c) for c in z["categories"]], z["clock_features"]
    seq = z["seq"].astype(np.int64)
    tr, va = z["split"] == "train", z["split"] == "val"
    C, sv = len(cats), seq[va]

    # Evaluation pieces, built exactly as in evaluate_v3_final.py
    tf = TimingFeaturizer(cats, clock).fit(seq[tr])
    X, names = tf.transform(seq), tf.names_
    ccols = [i for i, n in enumerate(names) if n.split("_")[0] in ("center", "first", "last")]
    Tc = StandardScaler().fit(X[tr][:, ccols]).transform(X[va][:, ccols])
    cnt = category_counts(sv, C)
    pairs120, pairs60 = matched_totals_pairs(cnt, 120, 5), matched_totals_pairs(cnt, 60, 5)
    pdist = np.linalg.norm(Tc[pairs120[:, 0]] - Tc[pairs120[:, 1]], axis=1)
    mid = sleep_midpoint_hours(sv, cats.index("sleep"))

    def scores(lab):
        return {"P3_ratio": midpoint_ratio(lab, pairs60, mid)["ratio"], "P4_AUC": M.timing_split_auc(lab, pairs120, pdist)}

    emb = {}
    for s, pat in MODEL_SETS["m_big2"].items():
        run = Path(sorted(glob.glob(str(ROOT / pat)))[-1])
        emb[s] = posterior_means(load_checkpoint(run / "best.pt")[0], torch.from_numpy(seq).long())["timing_mu"]
        print(f"encoded seed {s} ({time.time() - t0:.0f}s)", flush=True)
    R = {n: np.hstack([emb[s] for s in seeds]) for n, seeds in ENS.items()}

    fs = FeatureSet("eng", False, True, cats, clock).fit(seq[tr])
    E = fs.transform(seq, category_counts(seq, C))
    E = StandardScaler().fit(E[tr]).transform(E)

    rows = []
    # Current method: k-means on the vectors / features themselves
    lab = {n: M.kmeans_labels(R[n][tr], R[n][va], K, 0, scale=False) for n in ENS}
    sc = [scores(lab[n]) for n in ENS]
    rows.append({"input": "final model", "method": "k-means on vectors (current)", "dim": 48,
                 "A_vs_B_ARI": adjusted_rand_score(lab["A"], lab["B"]), "across_UMAP_seeds_ARI": np.nan,
                 **{k: np.mean([x[k] for x in sc]) for k in sc[0]}})
    elab = {s: M.kmeans_labels(E[tr], E[va], K, s, scale=False) for s in (42, 43, 44)}
    sc = [scores(l) for l in elab.values()]
    rows.append({"input": "hand-built", "method": "k-means on features (current)", "dim": E.shape[1],
                 "A_vs_B_ARI": np.mean([adjusted_rand_score(elab[a], elab[b]) for a, b in combinations(elab, 2)]),
                 "across_UMAP_seeds_ARI": np.nan, **{k: np.mean([x[k] for x in sc]) for k in sc[0]}})
    print(pd.DataFrame(rows).round(3).to_string(), flush=True)

    for dim in DIMS:
        # Final model: each ensemble mapped with each UMAP seed
        ul = {(n, u): M.kmeans_labels(*umap_map(R[n][tr], R[n][va], dim, u), K, 0, scale=False)
              for n in ENS for u in UMAP_SEEDS}
        sc = [scores(l) for l in ul.values()]
        rows.append({"input": "final model", "method": "UMAP + k-means", "dim": dim,
                     "A_vs_B_ARI": np.mean([adjusted_rand_score(ul[("A", u)], ul[("B", u)]) for u in UMAP_SEEDS]),
                     "across_UMAP_seeds_ARI": np.mean([adjusted_rand_score(ul[(n, a)], ul[(n, b)])
                                                       for n in ENS for a, b in combinations(UMAP_SEEDS, 2)]),
                     **{k: np.mean([x[k] for x in sc]) for k in sc[0]}})
        # Control: hand-built features, the only randomness being UMAP's seed
        el = {u: M.kmeans_labels(*umap_map(E[tr], E[va], dim, u), K, 0, scale=False) for u in UMAP_SEEDS}
        sc = [scores(l) for l in el.values()]
        rows.append({"input": "hand-built", "method": "UMAP + k-means", "dim": dim, "A_vs_B_ARI": np.nan,
                     "across_UMAP_seeds_ARI": np.mean([adjusted_rand_score(el[a], el[b]) for a, b in combinations(el, 2)]),
                     **{k: np.mean([x[k] for x in sc]) for k in sc[0]}})
        print(pd.DataFrame(rows[-2:]).round(3).to_string(), f"({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    (ROOT / "outputs/v3").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "outputs/v3/umap_groups_check.csv", index=False)

    f = lambda v: "" if pd.isna(v) else f"{v:.3f}"  # noqa: E731
    lines = ["# UMAP before k-means: are the groups more reproducible? (2022 validation, exploratory)", "",
             f"Generated by `scripts/umap_groups_check.py` with umap-learn {umap.__version__} (n_neighbors 30, min_dist 0,",
             f"UMAP fitted on 2022 training days, validation days placed with transform; UMAP seeds {UMAP_SEEDS}).",
             "k = 6, 50 k-means restarts. Final model = M_big2 ensembles A (42-44) and B (45-47). Not a held-out result.", "",
             "- **A vs B ARI:** the two ensembles' groupings (for hand-built features: k-means seeds 42-44).",
             "- **Across UMAP seeds ARI:** the same input mapped with different UMAP seeds (UMAP's own randomness).",
             "- **P3 ratio** and **P4 AUC:** whether groups split same-total days by sleep timing / timing in general.", "",
             "| Input | Method | Dims | A vs B ARI | Across UMAP seeds ARI | P3 sleep ratio | P4 AUC |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in df.itertuples():
        lines.append(f"| {r.input} | {r.method} | {r.dim} | {f(r.A_vs_B_ARI)} | {f(r.across_UMAP_seeds_ARI)} | "
                     f"{f(r.P3_ratio)} | {f(r.P4_AUC)} |")
    (ROOT / "docs/umap_groups_check.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
