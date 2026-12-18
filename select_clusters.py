"""Select the clustering specification separately for each accident-process role."""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import cluster_fit
from cluster_fit import ROLES
from pareto_selection import select_tchebycheff_configuration


def read_csv(path):
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def normalized_id(series):
    # Keep string IDs intact but normalize CSV numeric IDs such as "12.0".
    return series.astype(str).str.strip().str.replace(r"\.0$", "", regex=True)


def normalized_text(value):
    """Text key used only to verify unit/embedding alignment."""
    text = (
        unicodedata.normalize("NFC", str(value)).replace("’", "'").replace("\x92", "'")
    )
    return re.sub(r"\s+", " ", text).strip()


def load_inputs(config, output):
    dc = config["data"]
    up = Path(dc["units_path"])
    ep = Path(dc["embeddings_path"])
    if not up.is_file():
        raise FileNotFoundError(f"Unit table not found: {up}")
    if not ep.is_file():
        raise FileNotFoundError(
            f"Required embeddings are missing: {ep}. Place the aligned embedding export at this path; this pipeline does not encode text or switch embedding models."
        )
    units = read_csv(up)
    emb = read_csv(ep)
    needed = [
        dc[k]
        for k in (
            "accident_id_col",
            "fact_id_col",
            "unit_id_col",
            "text_col",
            "role_col",
        )
    ]
    missing = [c for c in needed if c not in units]
    if missing:
        raise ValueError(f"Missing unit columns: {missing}")
    idcol = dc["embedding_id_col"]
    if idcol not in emb:
        raise ValueError(f"Embedding ID column {idcol!r} missing from {ep}")
    dimcols = [c for c in emb if str(c).startswith(dc["embedding_dimensions_prefix"])]
    if not dimcols:
        raise ValueError(
            f"No embedding dimensions beginning with {dc['embedding_dimensions_prefix']!r}"
        )
    all_units = units.copy()
    all_units["_accident_id"] = normalized_id(all_units[dc["accident_id_col"]])
    # Use the configured unit key for the globally aligned embedding join;
    # preserve the source fact identifier separately for auditing.
    all_units["_source_fact_id"] = normalized_id(all_units[dc["fact_id_col"]])
    all_units["_fact_id"] = normalized_id(all_units[dc["unit_id_col"]])
    all_units["_role"] = all_units[dc["role_col"]].astype(str).str.strip().str.upper()
    all_units["_text"] = all_units[dc["text_col"]].fillna("").astype(str)
    validflag = (
        all_units[dc["valid_col"]]
        .astype(str)
        .str.lower()
        .isin(["true", "1", "yes", "y"])
        if dc.get("valid_col") in all_units
        else pd.Series(True, index=all_units.index)
    )
    rolevalid = all_units["_role"].isin(ROLES)
    nonempty = all_units["_text"].str.strip().ne("")
    eligible = validflag & rolevalid & nonempty
    embed = emb.copy()
    embed["_join_id"] = normalized_id(embed[idcol])
    all_units["_join_id"] = all_units["_fact_id"]
    if embed["_join_id"].duplicated().any():
        dups = (
            embed.loc[embed["_join_id"].duplicated(keep=False), "_join_id"]
            .head()
            .tolist()
        )
        raise ValueError(f"Embedding IDs are not unique; examples: {dups}")
    embed = embed.set_index("_join_id", drop=False)
    ids = set(embed.index)
    unmatched = all_units.loc[
        eligible & ~all_units["_join_id"].isin(ids),
        ["_accident_id", "_fact_id", "_role"],
    ].copy()
    matched = all_units.loc[eligible & all_units["_join_id"].isin(ids)].copy()
    source_accidents = set(all_units["_accident_id"].dropna())
    eligible_accidents = set(all_units.loc[eligible, "_accident_id"].dropna())
    no_role_accidents = sorted(source_accidents - eligible_accidents)
    pd.DataFrame(
        {
            "accident_id": no_role_accidents,
            "reason": "no valid non-empty A0/A1/B/C factual unit",
        }
    ).to_csv(output / "audit_excluded_accidents.csv", index=False)
    audit = {
        "source_units": len(units),
        "excluded_other_role_units": int((all_units["_role"] == "AUTRE").sum()),
        "excluded_non_target_role_units": int(
            (~all_units["_role"].isin((*ROLES, "AUTRE"))).sum()
        ),
        "role_counts_before_filter": all_units["_role"]
        .value_counts(dropna=False)
        .to_dict(),
        "excluded_invalid_units": int((~validflag).sum()),
        "excluded_empty_text_units": int((validflag & rolevalid & ~nonempty).sum()),
        "valid_A0_A1_B_C_units_before_embedding_join": int(eligible.sum()),
        "matched_valid_units": len(matched),
        "unmatched_valid_units": len(unmatched),
        "unmatched_accidents": int(unmatched["_accident_id"].nunique()),
        "source_accidents": len(source_accidents),
        "accidents_without_valid_A0_A1_B_C_units": len(no_role_accidents),
        "extra_embedding_rows": int(
            (~embed.index.isin(set(matched["_join_id"]))).sum()
        ),
        "embedding_dimension": len(dimcols),
        "join": f"units.{dc['unit_id_col']} = embeddings.{idcol}",
        "unit_key_note": "The configured unit key is used for an explicit one-to-one embedding join.",
    }
    unmatched.to_csv(output / "audit_unmatched_units.csv", index=False)
    (output / "audit_alignment.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if dc.get("fail_on_unmatched_units", True) and len(unmatched):
        raise ValueError(
            f"{len(unmatched)} valid A0/A1/B/C units lack configured embeddings; see audit_unmatched_units.csv. No rows were silently dropped."
        )
    if matched["_fact_id"].duplicated().any():
        raise ValueError("fact_id must be unique after valid-role filtering")
    # Identifier presence does not prove alignment: two files can share an ID
    # range while numbering different sentences. When the export carries the
    # encoded text, every unit must match the text that produced its vector.
    text_col = dc.get("embedding_text_col")
    if text_col:
        if text_col not in emb:
            raise ValueError(f"Embedding text column {text_col!r} missing from {ep}")
        unit_text = matched["_text"].map(normalized_text).to_numpy()
        embedded_text = (
            embed.loc[matched["_join_id"], text_col].map(normalized_text).to_numpy()
        )
        mismatch = unit_text != embedded_text
        audit["text_alignment_checked"] = True
        audit["text_alignment_mismatches"] = int(mismatch.sum())
        (output / "audit_alignment.json").write_text(
            json.dumps(audit, indent=2), encoding="utf-8"
        )
        if mismatch.any():
            pd.DataFrame(
                {
                    "_fact_id": matched.loc[mismatch, "_fact_id"].to_numpy(),
                    "unit_text": matched.loc[mismatch, "_text"].to_numpy(),
                    "embedded_text": embed.loc[
                        matched.loc[mismatch, "_join_id"], text_col
                    ].to_numpy(),
                }
            ).to_csv(output / "audit_text_mismatches.csv", index=False)
            raise ValueError(
                f"{int(mismatch.sum())} of {len(matched)} units do not match the text of their "
                "embedding row; the unit and embedding keys are not aligned. "
                "See audit_text_mismatches.csv."
            )
    else:
        audit["text_alignment_checked"] = False
        (output / "audit_alignment.json").write_text(
            json.dumps(audit, indent=2), encoding="utf-8"
        )
        if dc.get("require_text_alignment", False):
            raise ValueError(
                "require_text_alignment is set but no embedding_text_col is configured"
            )
        print(
            "WARNING: embedding alignment checked on identifiers only; set data.embedding_text_col "
            "to verify that each vector was computed from the unit's own text.",
            flush=True,
        )
    vectors = embed.loc[matched["_join_id"], dimcols].to_numpy(dtype=np.float32)
    if not np.isfinite(vectors).all():
        raise ValueError("Configured embedding vectors contain non-finite values")
    if dc.get("normalize_embeddings", True):
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    matched = matched.drop(columns="_join_id").reset_index(drop=True)
    return matched, vectors, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("settings/clustering.yaml"))
    parser.add_argument("--units", type=Path, required=True)
    parser.add_argument("--embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    config["data"].update(
        units_path=str(args.units), embeddings_path=str(args.embeddings)
    )
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "config_resolved.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    units, embeddings, _ = load_inputs(config, args.output)
    pd.DataFrame({"accident_id": sorted(units["_accident_id"].unique())}).to_csv(
        args.output / "accident_factor_matrix.csv", index=False
    )
    for role in ROLES:
        metrics = cluster_fit.evaluate_candidates(
            role, units, embeddings, config, args.output
        )
        themes, summary = cluster_fit.evaluate_resampling_stability(
            role, units, embeddings, config, args.output, metrics
        )
        merged = metrics.merge(
            summary[["configuration_id", "stability"]],
            on="configuration_id",
            how="left",
        )
        table, selected, rule = select_tchebycheff_configuration(merged)
        table.to_csv(args.output / "discovery" / role / "selection.csv", index=False)
        space = (
            "umap"
            if config["screening"]["umap"].get("enabled", True)
            else "cluster_space"
        )
        cluster_fit.materialize_selected_partition(
            role, units, selected, args.output, themes, cluster_space_name=space
        )
        print(f"{role}: {selected} ({rule})", flush=True)


if __name__ == "__main__":
    main()
