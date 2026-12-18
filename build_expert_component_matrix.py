"""Accident-by-component matrix from the expert grouping of HDBSCAN clusters.

Every factual unit of a selected cluster inherits the component of its cluster
(consensus grouping); clusters grouped as NON INFORMATIF and HDBSCAN noise give
no component. An accident has component k when at least one of its units does.
The output has the format read by run_network_from_matrix.py and by the TDM
(theme_dictionary.run): accident_factor_matrix.csv, factor_dictionary.csv,
curation_manifest.json and manifest.json.

Run from text/:
  python bayesian_network/build_expert_component_matrix.py \
    --source-run bayesian_network/runs/btp_masonry_gold_v3_qwen3_4b_leaf \
    --grouping bayesian_network/expert_components/consensus_grouping.csv \
    --definitions bayesian_network/expert_components/component_definitions.csv \
    --output-dir bayesian_network/runs/expert_components_masonry
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

TEXT_ROOT = Path.cwd()
ROLES = ("A0", "A1", "B", "C")


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (TEXT_ROOT / path).resolve()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--source-run", required=True)
    ap.add_argument("--grouping", required=True)
    ap.add_argument("--definitions", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--min-component-accidents", type=int, default=1)
    args = ap.parse_args()
    source, grouping_path, definitions_path, output = map(
        resolve, (args.source_run, args.grouping, args.definitions, args.output_dir)
    )

    grouping = pd.read_csv(grouping_path)
    definitions = pd.read_csv(definitions_path).set_index("component_id")
    accidents = pd.read_csv(
        source / "accident_factor_matrix.csv",
        usecols=["accident_id"],
        dtype={"accident_id": str},
    )["accident_id"]
    units = []
    for role in ROLES:
        a = pd.read_csv(
            source / "discovery" / role / "selected" / "topic_assignments.csv",
            dtype={"accident_id": str},
        )
        clusters = set(a["topic_id"].dropna())
        mapped = set(grouping.loc[grouping.role == role, "cluster_id"])
        if clusters != mapped:
            raise SystemExit(
                f"[{role}] grouping does not cover exactly the selected clusters: "
                f"missing {sorted(clusters - mapped)[:5]}, extra {sorted(mapped - clusters)[:5]}"
            )
        units.append(a)
    units = pd.concat(units, ignore_index=True)
    units = units.merge(
        grouping[["cluster_id", "component_id"]],
        left_on="topic_id",
        right_on="cluster_id",
        how="left",
    )
    units["component_id"] = units["component_id"].fillna("")
    units.loc[units["component_id"].str.endswith("_NONE"), "component_id"] = ""
    labelled = units[units["component_id"].ne("")]

    components = [c for c in definitions.index if c in set(labelled["component_id"])]
    matrix = pd.DataFrame(0, index=accidents, columns=components, dtype=np.int8)
    for comp, grp in labelled.groupby("component_id"):
        matrix.loc[grp["accident_id"].unique(), comp] = 1
    counts = matrix.sum()
    dropped = counts[counts < args.min_component_accidents].index.tolist()
    matrix = matrix.drop(columns=dropped)
    components = list(matrix.columns)

    dictionary = pd.DataFrame(
        [
            {
                "factor_id": c,
                "role": definitions.loc[c, "role"],
                "llm_label": definitions.loc[c, "label_en"],
                "llm_description": definitions.loc[c, "definition_en"],
                "label_fr": definitions.loc[c, "label_fr"],
                "label_source": "expert_grouping_of_clusters",
                "cluster_count": int((grouping["component_id"] == c).sum()),
                "unit_count": int((labelled["component_id"] == c).sum()),
                "accident_count": int(matrix[c].sum()),
                "accident_percent": round(100 * float(matrix[c].mean()), 2),
            }
            for c in components
        ]
    )

    output.mkdir(parents=True, exist_ok=True)
    matrix.index.name = "accident_id"
    matrix.reset_index().to_csv(output / "accident_factor_matrix.csv", index=False)
    dictionary.to_csv(output / "factor_dictionary.csv", index=False, encoding="utf-8")
    labelled[
        ["accident_id", "fact_id", "role", "topic_id", "component_id", "sentence"]
    ].to_csv(output / "unit_component_assignments.csv", index=False, encoding="utf-8")
    values = matrix.to_numpy()
    role_of = dictionary.set_index("factor_id")["role"]
    roles_present = pd.DataFrame(
        {
            r: matrix[[c for c in components if role_of[c] == r]].any(axis=1)
            for r in ROLES
        }
    ).sum(axis=1)
    audit = {
        "accidents": int(len(matrix)),
        "components": len(components),
        "components_by_role": {r: int((dictionary.role == r).sum()) for r in ROLES},
        "excluded_below_min_accidents": dropped,
        "units_clustered": int(units["topic_id"].notna().sum()),
        "units_with_component": int(len(labelled)),
        "units_in_non_informative_clusters": int(
            units["topic_id"].notna().sum() - len(labelled)
        ),
        "accidents_without_component": int((values.sum(axis=1) == 0).sum()),
        "components_per_accident": {
            "mean": float(values.sum(axis=1).mean()),
            "median": float(np.median(values.sum(axis=1))),
            "max": int(values.sum(axis=1).max()),
        },
        "roles_per_accident": {
            str(int(k)): int(v)
            for k, v in roles_present.value_counts().sort_index().items()
        },
    }
    (output / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    curation = {
        "status": "complete",
        "method": "expert_grouping_of_clusters",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_run": str(source),
        "grouping_path": str(grouping_path),
        "grouping_sha256": sha256(grouping_path),
        "definitions_sha256": sha256(definitions_path),
        "code_sha256": sha256(Path(__file__)),
        "matrix_sha256": sha256(output / "accident_factor_matrix.csv"),
        "dictionary_sha256": sha256(output / "factor_dictionary.csv"),
    }
    (output / "curation_manifest.json").write_text(
        json.dumps(curation, indent=2), encoding="utf-8"
    )
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "kind": "curated_accident_component_matrix",
                "source_run": str(source),
                "curation_manifest_sha256": sha256(output / "curation_manifest.json"),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"Matrix: {output}")


if __name__ == "__main__":
    main()
