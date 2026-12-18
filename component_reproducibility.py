"""Refit the chosen UMAP and HDBSCAN specification on narrative subsamples."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed

import cluster_fit as sp

ROLES = ("A0", "A1", "B", "C")
PARAMS = (
    "umap_n_neighbors",
    "umap_n_components",
    "umap_min_dist",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
    "hdbscan_cluster_selection_method",
)


def jaccard(a: set, b: set) -> float:
    union = a | b
    return len(a & b) / len(union) if union else np.nan


def one_resample(
    role, rep, X, accident_ids, ref_cluster, ref_comp, params, config, seed, fraction
):
    frame = pd.DataFrame({"_accident_id": accident_ids})
    rng = np.random.default_rng(seed + sp.ROLE_RANK[role] * 10000 + rep)
    chosen = sp._sample_accidents(frame, fraction, rng)
    idx = np.flatnonzero(frame["_accident_id"].isin(chosen).to_numpy())
    labels, _ = sp._fit_cluster_with_embedding((), X[idx], params, seed, config)
    rc, rk, acc = ref_cluster[idx], ref_comp[idx], accident_ids[idx]

    cluster_rows = [
        {
            "role": role,
            "repetition": rep,
            "cluster_label": int(c),
            "n_reference_units": int((rc == c).sum()),
            "best_jaccard": sp._best_jaccard(rc, labels, int(c)),
        }
        for c in np.unique(ref_cluster[ref_cluster >= 0])
    ]

    inherited = np.full(len(idx), -1)
    for lab in np.unique(labels[labels >= 0]):
        votes = rk[(labels == lab) & (rk >= 0)]
        if len(votes):
            inherited[labels == lab] = np.bincount(votes).argmax()
    comp_rows = []
    for k in np.unique(ref_comp[ref_comp >= 0]):
        ref_units = set(np.flatnonzero(rk == k))
        new_units = set(np.flatnonzero(inherited == k))
        comp_rows.append(
            {
                "role": role,
                "repetition": rep,
                "component_index": int(k),
                "n_reference_units": len(ref_units),
                "unit_jaccard": jaccard(ref_units, new_units) if ref_units else np.nan,
                "accident_jaccard": (
                    jaccard(set(acc[list(ref_units)]), set(acc[list(new_units)]))
                    if ref_units
                    else np.nan
                ),
            }
        )
    return cluster_rows, comp_rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source-run", required=True)
    ap.add_argument("--grouping", required=True)
    ap.add_argument("--embeddings", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seed", type=int, default=20261216)
    ap.add_argument(
        "--n-resampling",
        type=int,
        default=None,
        help="default: value of the source run",
    )
    ap.add_argument("--workers", type=int, default=-1)
    args = ap.parse_args()
    source, out = Path(args.source_run), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(
        (source / "config_resolved.yaml").read_text(encoding="utf-8")
    )
    sel_cfg = config["clustering_selection"]
    n_rep = int(args.n_resampling or sel_cfg["n_resampling"])
    fraction, seed = float(sel_cfg["resampling_fraction"]), int(args.seed)
    grouping = pd.read_csv(Path(args.grouping))

    role_data, fact_ids = {}, set()
    for role in ROLES:
        a = pd.read_csv(
            source / "discovery" / role / "selected" / "topic_assignments.csv",
            dtype={"accident_id": str},
        )
        labels = np.load(
            source / "discovery" / role / "selected" / "labels.npy"
        ).astype(int)
        if len(a) != len(labels):
            raise SystemExit(f"[{role}] assignments and labels differ in length")
        sel = pd.read_csv(source / "discovery" / role / "selection.csv")
        row = sel[sel["selected"].astype(str).str.lower() == "true"].iloc[0]
        params = {k: sp._to_python_value(row[k]) for k in PARAMS}
        g = grouping[grouping.role == role].set_index("cluster_id")["component_id"]
        comps = sorted(c for c in g.unique() if not str(c).endswith("_NONE"))
        comp_index = {c: i for i, c in enumerate(comps)}
        cluster_comp = {
            int(cid.split("_")[1]): comp_index.get(g[cid], -1) for cid in g.index
        }
        ref_comp = np.array([cluster_comp.get(l, -1) if l >= 0 else -1 for l in labels])
        role_data[role] = dict(
            assign=a,
            labels=labels,
            params=params,
            comps=comps,
            ref_comp=ref_comp,
            configuration_id=row["configuration_id"],
        )
        fact_ids |= set(a["fact_id"].astype(int))

    print(f"Reading embeddings for {len(fact_ids)} units", flush=True)
    ids, X_all = sp.read_embeddings(Path(args.embeddings), fact_ids, "fact_id", "dim_")
    row_of = pd.Series(np.arange(len(ids)), index=ids)

    tasks = []
    for role, d in role_data.items():
        X = X_all[row_of.loc[d["assign"]["fact_id"].astype(int)].to_numpy()]
        acc = d["assign"]["accident_id"].to_numpy()
        for rep in range(n_rep):
            tasks.append(
                delayed(one_resample)(
                    role,
                    rep,
                    X,
                    acc,
                    d["labels"],
                    d["ref_comp"],
                    d["params"],
                    config,
                    seed,
                    fraction,
                )
            )
    print(f"{len(tasks)} refits ({n_rep} per role)", flush=True)
    results = Parallel(n_jobs=args.workers, verbose=5)(tasks)
    clusters = pd.DataFrame([r for c, _ in results for r in c])
    comps = pd.DataFrame([r for _, k in results for r in k])
    comps["component_id"] = [
        role_data[r]["comps"][i] for r, i in zip(comps.role, comps.component_index)
    ]
    comps.to_csv(out / "component_stability_replicates.csv", index=False)

    obs = comps[comps.n_reference_units > 0]
    per_comp = (
        obs.groupby(["role", "component_id"])
        .agg(
            unit_stability=("unit_jaccard", "mean"),
            unit_stability_sd=("unit_jaccard", "std"),
            accident_stability=("accident_jaccard", "mean"),
            n_observable_reps=("repetition", "nunique"),
        )
        .reset_index()
    )
    per_comp.to_csv(out / "component_stability.csv", index=False)

    cl = (
        clusters[clusters.n_reference_units > 0]
        .groupby(["role", "cluster_label"])
        .best_jaccard.mean()
    )
    summary = []
    for role, d in role_data.items():
        stored = pd.read_csv(source / "discovery" / role / "selection.csv")
        stored = float(
            stored.loc[
                stored.configuration_id == d["configuration_id"], "stability"
            ].iloc[0]
        )
        pc = per_comp[per_comp.role == role]
        summary.append(
            {
                "role": role,
                "configuration_id": d["configuration_id"],
                "clusters": int((d["labels"] >= 0).any() and d["labels"].max() + 1),
                "cluster_stability_stored": round(stored, 3),
                "cluster_stability_recomputed": round(float(cl.loc[role].mean()), 3),
                "components": len(pc),
                "component_unit_stability": round(float(pc.unit_stability.mean()), 3),
                "component_accident_stability": round(
                    float(pc.accident_stability.mean()), 3
                ),
                "components_unit_stability_below_0.5": int(
                    (pc.unit_stability < 0.5).sum()
                ),
            }
        )
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "reproducibility_summary.csv", index=False)
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_run": str(source),
                "grouping": str(Path(args.grouping)),
                "n_resampling": n_rep,
                "resampling_fraction": fraction,
                "random_state": seed,
                "rule": "new clusters inherit the majority full-data component of their units",
            },
            indent=2,
        )
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
