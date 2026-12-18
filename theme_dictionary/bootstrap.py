"""Bootstrap reproducibility of the TDM themes.

Reports are resampled with replacement (H replicates). In each replicate the
whole TDM procedure of theme_dictionary.run is repeated with the same settings:
the candidate dictionary is mined again with the same support threshold
n_T, the activation probabilities are estimated by EM from the same three
starts, and themes are pruned with the same 0.5 log n rule. A
multi-component theme is identified across replicates by its set of
components. Its selection frequency is the proportion of replicates in which
it is retained; its candidate frequency is the proportion in which it reaches
n_T and can therefore be considered at all.

Components are held fixed, as in the network bootstrap. Each replicate is
checkpointed, so an interrupted job resumes where it stopped.

The replicates can be shared between several jobs: with --chunks N --chunk i,
a job computes only the replicates h with h mod N = i, and neither the
reference fit nor the summary. A final call with --aggregate-only computes the
reference fit and the selection frequencies. The draws are fixed by the seed,
so the result does not depend on how the replicates were shared.

Run from text/:
  python -m theme_dictionary.bootstrap \
    --config <run>/tdm_selection/config_selected.yaml \
    --source-run <run>/matrix --output-dir <run>/tdm_bootstrap --replicates 100 --k 3
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .model import ComplexityLimitError, mine_dictionary, unique_baskets
from .run import fit_one, load_inputs, log, resolve


def theme_key(theme, factor_ids) -> str:
    return "+".join(sorted(factor_ids[i] for i in theme.items))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--source-run", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--replicates", type=int, default=100)
    ap.add_argument("--k", type=int, choices=(1, 3), default=3)
    ap.add_argument("--seed", type=int, default=20261124)
    ap.add_argument(
        "--min-count", type=int, default=None, help="override n_T (smoke tests only)"
    )
    ap.add_argument(
        "--chunks", type=int, default=1, help="number of jobs sharing the replicates"
    )
    ap.add_argument(
        "--chunk",
        type=int,
        default=None,
        help="index of this job, 0..chunks-1 (replicates only)",
    )
    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="reference fit and summary, no replicate",
    )
    args = ap.parse_args()

    config = yaml.safe_load(resolve(args.config).read_text(encoding="utf-8"))
    config["data"]["source_run"] = str(resolve(args.source_run))
    if args.min_count is not None:
        config["model"]["min_observed_count"] = args.min_count
    model = config["model"]
    matrix, dictionary, baskets, _ = load_inputs(config)
    factor_ids = dictionary["factor_id"].tolist()
    roles = dictionary["role"].tolist()
    label = dict(zip(dictionary["factor_id"], dictionary["display_label"]))
    n = len(baskets)
    out = resolve(args.output_dir)
    (out / "replicates").mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(
        json.dumps(
            {
                "replicates": args.replicates,
                "k": args.k,
                "seed": args.seed,
                "min_observed_count": int(model["min_observed_count"]),
                "max_theme_length": int(model["max_theme_length"]),
                "accidents": n,
                "source_run": config["data"]["source_run"],
                "scheme": "nonparametric bootstrap of reports; dictionary re-mined in each replicate",
            },
            indent=2,
        )
    )

    # full-data reference fit (needed to know which themes the paper reports)
    def fit(sample_baskets, workdir: Path, tag: str):
        candidates = mine_dictionary(
            sample_baskets,
            roles,
            int(model["max_theme_length"]),
            int(model["min_observed_count"]),
        )
        result = fit_one(
            args.k, candidates, unique_baskets(sample_baskets), config, workdir, tag
        )
        multi_cand = {theme_key(t, factor_ids) for t in candidates if len(t.items) > 1}
        retained = {
            theme_key(candidates[i], factor_ids): float(th)
            for i, th in zip(result["active"], result["theta"])
            if len(candidates[i].items) > 1
        }
        return multi_cand, retained

    rng = np.random.default_rng(args.seed)
    draws = [
        rng.integers(0, n, size=n) for _ in range(args.replicates)
    ]  # fixed in advance
    mine = (
        []
        if args.aggregate_only
        else [
            h
            for h in range(args.replicates)
            if args.chunk is None or h % args.chunks == args.chunk
        ]
    )
    for h in mine:
        path = out / "replicates" / f"replicate_{h:04d}.json"
        if path.exists():
            continue
        started = time.monotonic()
        log(f"Bootstrap replicate {h + 1}/{args.replicates}")
        sample = [baskets[i] for i in draws[h]]
        work = out / "replicates" / f"work_{h:04d}"
        shutil.rmtree(work, ignore_errors=True)  # partial work of an interrupted run
        try:
            cand, ret = fit(sample, work, f"boot{h}")
            record = {
                "replicate": h,
                "status": "complete",
                "candidates": sorted(cand),
                "retained": ret,
            }
        except ComplexityLimitError as exc:
            record = {"replicate": h, "status": "infeasible", "error": str(exc)}
        record["seconds"] = time.monotonic() - started
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, indent=2))
        tmp.replace(path)  # never leave a truncated replicate file
        shutil.rmtree(work, ignore_errors=True)
    if args.chunk is not None:
        log(f"Chunk {args.chunk}/{args.chunks} done ({len(mine)} replicates)")
        return

    ref_path = out / "reference.json"
    if not ref_path.exists():
        log("Reference fit on the full data")
        cand, ret = fit(baskets, out / "reference_work", "reference")
        ref_path.write_text(
            json.dumps({"candidates": sorted(cand), "retained": ret}, indent=2)
        )
        shutil.rmtree(out / "reference_work", ignore_errors=True)
    reference = json.loads(ref_path.read_text())

    records = [
        json.loads(p.read_text())
        for p in sorted((out / "replicates").glob("replicate_*.json"))
    ]
    records = [r for r in records if r["replicate"] < args.replicates]
    missing = args.replicates - len(records)
    if missing:
        log(
            f"Warning: {missing} of {args.replicates} replicates are missing; resubmit the chunks to complete them"
        )
    done = [r for r in records if r["status"] == "complete"]
    keys = set(reference["retained"]) | {k for r in done for k in r["retained"]}
    rows = []
    for key in keys:
        sel = [key in r["retained"] for r in done]
        cand = [key in r["candidates"] for r in done]
        thetas = [r["retained"][key] for r in done if key in r["retained"]]
        ids = key.split("+")
        rows.append(
            {
                "theme": " + ".join(label[i] for i in ids),
                "factor_ids": key,
                "size": len(ids),
                "retained_full_data": key in reference["retained"],
                "theta_full_data": reference["retained"].get(key),
                "observed_count": int(matrix[ids].all(axis=1).sum()),
                "selection_frequency": float(np.mean(sel)) if done else np.nan,
                "candidate_frequency": float(np.mean(cand)) if done else np.nan,
                "selection_given_candidate": float(np.sum(sel) / max(1, np.sum(cand))),
                "theta_mean_when_retained": (
                    float(np.mean(thetas)) if thetas else np.nan
                ),
            }
        )
    table = pd.DataFrame(rows).sort_values(
        ["retained_full_data", "selection_frequency"], ascending=False
    )
    table.to_csv(out / "theme_selection_frequency.csv", index=False, encoding="utf-8")
    summary = {
        "replicates_requested": args.replicates,
        "replicates_complete": len(done),
        "replicates_missing": missing,
        "replicates_infeasible": sum(r["status"] == "infeasible" for r in records),
        "themes_retained_full_data": len(reference["retained"]),
        "full_data_themes_selected_in_80pct": int(
            ((table.retained_full_data) & (table.selection_frequency >= 0.8)).sum()
        ),
        "other_themes_selected_in_50pct": int(
            ((~table.retained_full_data) & (table.selection_frequency >= 0.5)).sum()
        ),
        "retained_per_replicate_mean": (
            float(np.mean([len(r["retained"]) for r in done])) if done else None
        ),
        "mean_seconds_per_replicate": (
            float(np.mean([r["seconds"] for r in records])) if records else None
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(table.head(25).to_string(index=False))


if __name__ == "__main__":
    main()
