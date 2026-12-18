"""Rebuild the BTP company-family unit files from the GOLD narrative_v3 corpus.

The earlier files in dataset/families/btp/ were exported from the pre-GOLD
units file (LLM role predictions, four classes, older segmentation). This
script rebuilds them from the expert-validated GOLD corpus (dataset/data_btp.csv,
five classes A0/A1/B/C/AUTRE) and the official accident-to-family table
(dataset/company_family_btp.csv, rules on the company activity label).

Unit identifiers: in GOLD, `fact_id` is the unit's rank within its narrative
and `doc_id` is unique across the corpus. Downstream code expects a unique
`fact_id`, so the exported files set `fact_id = doc_id` and keep the original
rank as `fact_rank`. Every unit keeps its exact text, role, validation
provenance and `uncertain` flag; AUTRE units are kept (the analysis excludes
them explicitly).

Run from text/:
  python scripts/build_gold_v3_families.py                 # all candidate families
  python scripts/build_gold_v3_families.py --family "Building construction and masonry"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

TEXT_ROOT = Path.cwd()
FAMILY_COLUMNS = [
    "company_code",
    "company_label",
    "coding_system",
    "macro_activity",
    "family",
    "is_local_analysis_candidate",
    "taxonomy_version",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gold", default="dataset/data_btp.csv")
    parser.add_argument("--families", default="dataset/company_family_btp.csv")
    parser.add_argument("--output-dir", default="dataset/families/btp_gold_v3")
    parser.add_argument(
        "--family",
        action="append",
        help="Family name to export (repeatable). Default: all candidate families",
    )
    args = parser.parse_args()
    gold_path, fam_path = TEXT_ROOT / args.gold, TEXT_ROOT / args.families
    output = TEXT_ROOT / args.output_dir

    gold = pd.read_csv(gold_path, dtype={"accident_id": str}, low_memory=False)
    if (
        gold["gold_version"].nunique() != 1
        or gold["gold_version"].iloc[0] != "narrative_v3"
    ):
        raise ValueError("Expected a single GOLD narrative_v3 corpus")
    if not gold["doc_id"].is_unique:
        raise ValueError("doc_id must be unique in the GOLD corpus")
    if gold.duplicated(["accident_id", "fact_id"]).any():
        raise ValueError("(accident_id, fact_id) must be unique in the GOLD corpus")
    families = pd.read_csv(fam_path, dtype={"accident_id": str}, low_memory=False)
    if families["accident_id"].duplicated().any():
        raise ValueError("Each accident must have exactly one family")

    units = gold.merge(
        families[["accident_id", *FAMILY_COLUMNS]], on="accident_id", how="left"
    )
    no_family = units.loc[units["family"].isna(), "accident_id"].nunique()
    units = units[units["family"].notna()].copy()
    units = units.rename(columns={"fact_id": "fact_rank"})
    units.insert(1, "fact_id", units["doc_id"])

    candidates = families.loc[
        families["is_local_analysis_candidate"]
        .astype(str)
        .str.lower()
        .isin(["true", "1"]),
        "family",
    ].unique()
    wanted = args.family or sorted(candidates)
    unknown = sorted(set(wanted) - set(families["family"]))
    if unknown:
        raise ValueError(f"Unknown families: {unknown}")

    output.mkdir(parents=True, exist_ok=True)
    report = []
    for name in wanted:
        subset = units[units["family"] == name].sort_values(
            ["accident_id", "fact_rank"]
        )
        path = output / f"data_btp_{slug(name)}.csv"
        subset.to_csv(path, index=False, encoding="utf-8")
        mapped = families.loc[families["family"] == name, "accident_id"].nunique()
        report.append(
            {
                "family": name,
                "file": path.name,
                "sha256": sha256(path),
                "accidents_in_family_table": int(mapped),
                "accidents_in_gold": int(subset["accident_id"].nunique()),
                "units": int(len(subset)),
                "units_by_role": {
                    k: int(v) for k, v in subset["pred_label"].value_counts().items()
                },
                "uncertain_units": int(
                    subset["uncertain"].astype(str).str.lower().eq("true").sum()
                ),
            }
        )
        print(
            f"{name}: {report[-1]['accidents_in_gold']}/{mapped} accidents in GOLD, "
            f"{len(subset)} units {report[-1]['units_by_role']}"
        )

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gold_path": str(gold_path),
        "gold_sha256": sha256(gold_path),
        "family_table_path": str(fam_path),
        "family_table_sha256": sha256(fam_path),
        "unit_id_note": "fact_id = GOLD doc_id (unique); fact_rank = GOLD fact_id (rank in narrative)",
        "gold_accidents_without_family": int(no_family),
        "families": report,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Manifest: {output / 'manifest.json'}")


if __name__ == "__main__":
    main()
