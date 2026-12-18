"""Encode factual units and preserve their identifiers for the clustering run."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

TEXT_ROOT = Path.cwd()
ROLES = ("A0", "A1", "B", "C")


def resolve(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else (TEXT_ROOT / path).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_units(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, low_memory=False)
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1", low_memory=False)


def load_codebook(path: Path) -> pd.DataFrame:
    entries = yaml.safe_load(path.read_text(encoding="utf-8"))["components"]
    frame = pd.DataFrame(entries)
    required = {"id", "role", "label", "text"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Codebook entries need {sorted(required)}")
    if frame["id"].duplicated().any() or not frame["role"].isin(ROLES).all():
        raise ValueError("Codebook IDs must be unique and roles in A0/A1/B/C")
    frame["residual"] = frame["residual"].eq(True) if "residual" in frame else False
    for role in ROLES:
        if not frame.loc[frame["role"] == role, "residual"].any():
            raise ValueError(f"Role {role} needs one residual entry (residual: true)")
    return frame


def write_atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    frame.to_csv(temp, index=False, encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--units", required=True)
    parser.add_argument(
        "--codebook",
        default=None,
        help="Optional component codebook, encoded with the same settings",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--id-col", default="fact_id")
    parser.add_argument("--accident-col", default="accident_id")
    parser.add_argument("--text-col", default="sentence")
    parser.add_argument("--role-col", default="pred_label")
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--max-seq-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--device", default=None, help="cuda, cpu or None for automatic"
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    units_path, output = resolve(args.units), resolve(args.output_dir)
    codebook_path = resolve(args.codebook) if args.codebook else None
    codebook_sha = sha256(codebook_path) if codebook_path else None
    units_out = output / "unit_embeddings.csv"
    codebook_out = output / "codebook_embeddings.csv"
    manifest_out = output / "manifest.json"
    if manifest_out.is_file() and not args.force:
        prior = json.loads(manifest_out.read_text(encoding="utf-8"))
        if (
            prior.get("status") == "complete"
            and prior.get("units_sha256") == sha256(units_path)
            and prior.get("codebook_sha256") == codebook_sha
            and prior.get("model") == args.model
            and prior.get("max_seq_length") == args.max_seq_length
        ):
            print(f"Reusing complete export: {output}")
            return
        raise ValueError(
            f"Existing export differs from the request: {output}; use --force"
        )

    units = read_units(units_path)
    for column in (args.id_col, args.accident_col, args.text_col, args.role_col):
        if column not in units:
            raise ValueError(f"Missing column {column!r} in {units_path}")
    units = units[units[args.text_col].fillna("").astype(str).str.strip().ne("")].copy()
    if units[args.id_col].duplicated().any():
        raise ValueError(f"{args.id_col} must be unique within {units_path}")
    codebook = load_codebook(codebook_path) if codebook_path else None

    import torch
    from sentence_transformers import SentenceTransformer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    model = SentenceTransformer(args.model, device=device, model_kwargs=kwargs)
    model.max_seq_length = args.max_seq_length

    def encode(texts: list[str]) -> np.ndarray:
        # Raw encoding, no instruction prompt, no normalisation: the downstream
        # pipeline normalises, and the codebook uses the same settings.
        return model.encode(
            texts,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=False,
        ).astype(np.float32)

    unit_vectors = encode(units[args.text_col].astype(str).tolist())
    if not np.isfinite(unit_vectors).all():
        raise ValueError("Non-finite unit embedding values")
    dims = [f"dim_{index:04d}" for index in range(unit_vectors.shape[1])]

    unit_frame = pd.concat(
        [
            units[[args.id_col, args.accident_col, args.role_col, args.text_col]]
            .rename(
                columns={
                    args.id_col: "fact_id",
                    args.accident_col: "accident_id",
                    args.role_col: "role",
                    args.text_col: "sentence",
                }
            )
            .reset_index(drop=True),
            pd.DataFrame(unit_vectors, columns=dims),
        ],
        axis=1,
    )
    write_atomic_csv(unit_frame, units_out)
    if codebook is not None:
        codebook_vectors = encode(codebook["text"].astype(str).tolist())
        if not np.isfinite(codebook_vectors).all():
            raise ValueError("Non-finite codebook embedding values")
        codebook_frame = pd.concat(
            [
                codebook[["id", "role", "label", "text", "residual"]].reset_index(
                    drop=True
                ),
                pd.DataFrame(codebook_vectors, columns=dims),
            ],
            axis=1,
        )
        write_atomic_csv(codebook_frame, codebook_out)

    manifest = {
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "units_path": str(units_path),
        "units_sha256": sha256(units_path),
        "codebook_path": str(codebook_path) if codebook_path else None,
        "codebook_sha256": codebook_sha,
        "model": args.model,
        "max_seq_length": args.max_seq_length,
        "prompt": None,
        "normalised": False,
        "dtype": "float16" if device == "cuda" else "float32",
        "unit_id_col": "fact_id",
        "text_col": "sentence",
        "n_units": len(unit_frame),
        "n_codebook_entries": 0 if codebook is None else len(codebook),
        "dimension": len(dims),
        "unit_embeddings_sha256": sha256(units_out),
        "codebook_embeddings_sha256": (
            sha256(codebook_out) if codebook is not None else None
        ),
    }
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: manifest[k] for k in ("n_units", "n_codebook_entries", "dimension")}
        )
    )


if __name__ == "__main__":
    main()
