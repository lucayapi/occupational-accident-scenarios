"""Fit and evaluate the UMAP–HDBSCAN candidate partitions."""

import hashlib
import itertools
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

ROLES = ("A0", "A1", "B", "C")
ROLE_RANK = {role: index for index, role in enumerate(ROLES)}
PARAMETER_KEYS = (
    "umap_n_neighbors",
    "umap_n_components",
    "umap_min_dist",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
    "hdbscan_cluster_selection_method",
)


def _log_progress(message: str) -> None:
    print(f"[theme-discovery] {message}", flush=True)


def resolve_n_workers(config: Mapping[str, Any]) -> int:
    """Resolve the outer parallel worker count from the allocated CPU budget.

    Slurm exposes the allocation through ``SLURM_CPUS_PER_TASK``.  Outside
    Slurm, the local CPU count is used.  One core is deliberately reserved for
    the parent process, logging and filesystem writes.
    """
    parallel_cfg = config.get("parallel", {})
    if not bool(parallel_cfg.get("enabled", True)):
        return 1
    configured = parallel_cfg.get("n_workers", "auto")
    allocated = os.environ.get("SLURM_CPUS_PER_TASK")
    available = int(allocated) if allocated else int(os.cpu_count() or 1)
    workers = available - 1 if configured in (None, "", "auto") else int(configured)
    max_workers = parallel_cfg.get("max_workers")
    if max_workers not in (None, ""):
        workers = min(workers, int(max_workers))
    return max(1, workers)


def _parallel_map(
    function: Any,
    tasks: Sequence[Any],
    config: Mapping[str, Any],
    *,
    progress_label: str | None = None,
) -> list[Any]:
    """Execute independent clustering tasks with bounded outer parallelism."""
    if not tasks:
        return []
    workers = resolve_n_workers(config)
    if workers <= 1:
        iterator: Iterable[Any] = (function(task) for task in tasks)
    else:
        iterator = None
    try:
        from joblib import Parallel, delayed
    except ImportError as error:
        raise ImportError(
            "joblib est requis lorsque le parallélisme est activé avec plusieurs workers."
        ) from error
    parallel_cfg = config.get("parallel", {})
    backend = str(parallel_cfg.get("backend", "loky"))
    if workers > 1:
        parallel_kwargs: dict[str, Any] = {
            "n_jobs": workers,
            "backend": backend,
            "batch_size": 1,
            "verbose": 0,
            "return_as": "generator",
        }
        iterator = Parallel(
            **parallel_kwargs,
        )(delayed(function)(task) for task in tasks)
    progress_config = config.get(
        "clustering_selection", config.get("validation", config.get("pareto", {}))
    )
    if progress_label and progress_config.get("show_progress", True):
        try:
            from tqdm.auto import tqdm

            iterator = tqdm(
                iterator,
                total=len(tasks),
                desc=progress_label,
                unit="task",
                file=sys.stdout,
                leave=True,
            )
        except ImportError:
            pass
    return list(iterator)


def _grid_values(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _to_python_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _to_python_value(value.item())
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, list):
        return [_to_python_value(item) for item in value]
    return value


def _normalize_hdbscan_min_samples(value: Any, default: int) -> int:
    """Return an integer min_samples value after CSV/YAML round-tripping."""
    value = _to_python_value(value)
    if value is None or (
        isinstance(value, str) and value.strip().lower() in {"", "nan", "none", "null"}
    ):
        return int(default)
    return int(value)


def parameter_plan(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Expand the configured HDBSCAN grid, optionally preceded by UMAP."""
    screening_cfg = config["screening"]
    umap_cfg = screening_cfg["umap"]
    hdbscan_cfg = screening_cfg["hdbscan"]
    keys = []
    if bool(umap_cfg.get("enabled", True)):
        keys.extend(
            [
                ("umap_n_neighbors", _grid_values(umap_cfg["n_neighbors"])),
                ("umap_n_components", _grid_values(umap_cfg["n_components"])),
                ("umap_min_dist", _grid_values(umap_cfg["min_dist"])),
            ]
        )
    keys.extend(
        [
            ("hdbscan_min_cluster_size", _grid_values(hdbscan_cfg["min_cluster_size"])),
            ("hdbscan_min_samples", _grid_values(hdbscan_cfg["min_samples"])),
            (
                "hdbscan_cluster_selection_method",
                _grid_values(hdbscan_cfg["cluster_selection_method"]),
            ),
        ]
    )
    names = [name for name, _ in keys]
    values = [vals for _, vals in keys]
    return [dict(zip(names, combination)) for combination in itertools.product(*values)]


def _sample_accidents(
    units: pd.DataFrame, fraction: float, rng: np.random.Generator
) -> set[str]:
    accidents = units["_accident_id"].drop_duplicates().to_numpy()
    size = max(1, int(round(len(accidents) * float(fraction))))
    return set(
        rng.choice(accidents, size=min(size, len(accidents)), replace=False).tolist()
    )


def _fit_cluster_with_embedding(
    texts: Sequence[str],
    embeddings: np.ndarray,
    params: Mapping[str, Any],
    random_state: int,
    config: Mapping[str, Any],
    *,
    return_membership_strength: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one candidate in either UMAP space or the original embedding space."""
    try:
        import hdbscan
    except ImportError as error:
        raise ImportError("hdbscan is required for clustering.") from error
    if len(embeddings) < 3:
        labels = np.full(len(embeddings), -1, dtype=int)
        reduced = np.asarray(embeddings)
        if return_membership_strength:
            return labels, reduced, np.zeros(len(labels), dtype=np.float32)
        return labels, reduced
    screening_cfg = config["screening"]
    umap_cfg = screening_cfg["umap"]
    hdbscan_cfg = screening_cfg["hdbscan"]
    use_umap = bool(umap_cfg.get("enabled", True))
    umap_model = None
    if use_umap:
        try:
            import umap
        except ImportError as error:
            raise ImportError(
                "umap-learn is required when screening.umap.enabled is true."
            ) from error
        n_neighbors = min(int(params["umap_n_neighbors"]), max(2, len(embeddings) - 1))
        n_components = min(
            int(params["umap_n_components"]), max(2, len(embeddings) - 1)
        )
        umap_model = umap.UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=float(params["umap_min_dist"]),
            metric=str(umap_cfg.get("metric", "cosine")),
            random_state=int(random_state),
            low_memory=bool(umap_cfg.get("low_memory", True)),
            n_jobs=int(umap_cfg.get("n_jobs", 1)),
        )
    min_cluster_size = min(
        int(params["hdbscan_min_cluster_size"]), max(2, len(embeddings))
    )
    min_samples = _normalize_hdbscan_min_samples(
        params.get("hdbscan_min_samples"), min_cluster_size
    )
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        cluster_selection_method=str(params["hdbscan_cluster_selection_method"]),
        metric=str(hdbscan_cfg.get("metric", "euclidean")),
        algorithm=str(hdbscan_cfg.get("algorithm", "best")),
        prediction_data=bool(hdbscan_cfg.get("prediction_data", True)),
    )
    cluster_space = (
        umap_model.fit_transform(embeddings) if umap_model is not None else embeddings
    )
    cluster_input = (
        np.asarray(cluster_space, dtype=np.float64)
        if str(hdbscan_cfg.get("algorithm", "best")) == "generic"
        else cluster_space
    )
    labels = clusterer.fit_predict(cluster_input)
    labels = np.asarray(labels, dtype=int)
    cluster_space = np.asarray(cluster_space)
    if return_membership_strength:
        strengths = np.asarray(
            getattr(clusterer, "probabilities_", np.where(labels >= 0, 1.0, 0.0)),
            dtype=np.float32,
        )
        return labels, cluster_space, strengths
    return labels, cluster_space


def _dbcv(X: np.ndarray, labels: np.ndarray, metric: str = "euclidean") -> float:
    """Compute the reference HDBSCAN DBCV score, returning NaN when undefined."""
    valid = np.asarray(labels) >= 0
    if valid.sum() < 3 or np.unique(np.asarray(labels)[valid]).size < 2:
        return float("nan")
    try:
        from hdbscan.validity import validity_index

        score = validity_index(
            np.asarray(X, dtype=np.float64),
            np.asarray(labels, dtype=int),
            metric=metric,
        )
        return float(score) if np.isfinite(score) else float("nan")
    except (ImportError, ValueError, RuntimeError, FloatingPointError):
        return float("nan")


def _cluster_space_settings(config: Mapping[str, Any]) -> tuple[str, str]:
    """Return the working-space name and DBCV metric for a screening config."""
    screening_cfg = config.get("screening", {})
    umap_cfg = screening_cfg.get("umap", {})
    hdbscan_cfg = screening_cfg.get("hdbscan", {})
    if bool(umap_cfg.get("enabled", True)):
        return "umap", "euclidean"
    return "original_embeddings", str(hdbscan_cfg.get("metric", "euclidean"))


def _evaluate_candidate_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Fit and score one full-data candidate in an isolated worker."""
    labels, reduced, membership_strength = _fit_cluster_with_embedding(
        (),
        task["embeddings"],
        task["params"],
        int(task["random_state"]),
        task["config"],
        return_membership_strength=True,
    )
    dbcv_indices = np.arange(len(labels))
    sample_size = task.get("dbcv_sample_size")
    if sample_size is not None and int(sample_size) < len(labels):
        rng = np.random.default_rng(int(task["random_state"]) + 100000)
        dbcv_indices = np.sort(rng.choice(len(labels), int(sample_size), replace=False))
    metrics = _candidate_metrics_from_accident_ids(task["accident_ids"], labels)
    return {
        "index": int(task["index"]),
        "configuration_id": str(task["configuration_id"]),
        "params": dict(task["params"]),
        "labels": labels.astype(np.int32),
        "membership_strength": membership_strength.astype(np.float32),
        "reduced": np.asarray(reduced, dtype=np.float32),
        "dbcv_umap": _dbcv(
            reduced[dbcv_indices],
            labels[dbcv_indices],
            metric=_cluster_space_settings(task["config"])[1],
        ),
        "dbcv_n_units": int(len(dbcv_indices)),
        "random_state": int(task["random_state"]),
        "metrics": metrics,
    }


def _candidate_metrics_from_accident_ids(
    accident_ids: Sequence[str], labels: np.ndarray
) -> dict[str, Any]:
    """Compute candidate diagnostics without serializing the full unit table."""
    selected_labels = np.asarray(labels, dtype=int)
    valid = selected_labels >= 0
    valid_labels = selected_labels[valid]
    accidents = np.asarray(accident_ids, dtype=str)
    supports = pd.Series(dtype=float)
    if valid.any():
        supports = (
            pd.DataFrame(
                {
                    "topic": valid_labels,
                    "accident_id": accidents[valid],
                }
            )
            .groupby("topic")["accident_id"]
            .nunique()
        )
    sizes = (
        pd.Series(valid_labels).value_counts() if valid.any() else pd.Series(dtype=int)
    )
    return {
        "n_units_sampled": int(len(selected_labels)),
        "n_accidents_sampled": int(np.unique(accidents).size),
        "n_clusters": int(len(np.unique(valid_labels))) if valid.any() else 0,
        "n_units_noise": int((~valid).sum()),
        "noise_fraction": float((~valid).mean()) if len(selected_labels) else 1.0,
        "coverage": float(valid.mean()) if len(selected_labels) else 0.0,
        "median_accident_support": (
            float(supports.median()) if not supports.empty else 0.0
        ),
        "mean_accident_support": float(supports.mean()) if not supports.empty else 0.0,
        "min_accident_support": int(supports.min()) if not supports.empty else 0,
        "max_accident_support": int(supports.max()) if not supports.empty else 0,
        "n_single_accident_clusters": (
            int((supports == 1).sum()) if not supports.empty else 0
        ),
        "median_cluster_size": float(sizes.median()) if not sizes.empty else 0.0,
        "min_cluster_size_observed": int(sizes.min()) if not sizes.empty else 0,
        "max_cluster_size_observed": int(sizes.max()) if not sizes.empty else 0,
    }


def _evaluate_stability_task(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Fit one resampled candidate and return cluster-wise Jaccard rows."""
    selected_indices = np.asarray(task["selected_indices"], dtype=int)
    resampled_labels, _ = _fit_cluster_with_embedding(
        (),
        np.asarray(task["embeddings"])[selected_indices],
        task["params"],
        int(task["random_state"]),
        task["config"],
    )
    reference = np.load(task["reference_path"])
    local_reference = np.asarray(reference)[selected_indices]
    rows = []
    for cluster_label in task["reference_clusters"]:
        rows.append(
            {
                "role": str(task["role"]),
                "configuration_id": str(task["configuration_id"]),
                "repetition": int(task["repetition"]),
                "cluster_label": int(cluster_label),
                "n_reference_units": int((local_reference == cluster_label).sum()),
                "best_jaccard": _best_jaccard(
                    local_reference, resampled_labels, int(cluster_label)
                ),
            }
        )
    return rows


def _configuration_id(role: str, index: int) -> str:
    return f"{role}_cfg_{int(index):03d}"


def _validation_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve clustering-selection settings with legacy config fallbacks."""
    values = dict(
        config.get("clustering_selection")
        or config.get("validation")
        or config.get("pareto")
        or {}
    )
    values.setdefault("random_state", int(config.get("random_state", 42)))
    values.setdefault("resampling_fraction", 0.8)
    values.setdefault("n_resampling", 30)
    values.setdefault("dbcv_sample_size", None)
    values.setdefault("selection_metric", "pareto_normalized_tchebycheff")
    values.setdefault("show_progress", True)
    seed_cfg = dict(values.get("seed_sensitivity") or {})
    seed_cfg.setdefault("enabled", True)
    seed_cfg.setdefault("seeds", list(range(1, 11)))
    values["seed_sensitivity"] = seed_cfg
    return values


def _discovery_role_dir(output_dir: Path, role: str) -> Path:
    return Path(output_dir) / "discovery" / role


def evaluate_candidates(
    role: str,
    units: pd.DataFrame,
    embeddings: np.ndarray,
    config: Mapping[str, Any],
    output_dir: Path,
    *,
    reestimate: bool = False,
) -> pd.DataFrame:
    """Fit every declared full-data candidate and persist labels plus DBCV diagnostics."""
    role_mask = units["_role"].eq(role).to_numpy()
    role_units = units.loc[role_mask].reset_index(drop=True)
    role_embeddings = np.asarray(embeddings[role_mask])
    validation_cfg = _validation_config(config)
    role_dir = _discovery_role_dir(output_dir, role)
    candidate_dir = role_dir / "candidate_partitions"
    candidate_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = role_dir / "candidate_metrics.csv"
    metadata_path = role_dir / "candidate_metadata.json"
    expected_random_state = int(validation_cfg["random_state"])
    plan = parameter_plan(config)
    candidate_signature = hashlib.sha256(
        json.dumps(
            {
                "version": "discovery_candidates_v2_grid_signature",
                "role": role,
                "random_state": expected_random_state,
                "parameter_plan": plan,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    cached_metadata: dict[str, Any] = {}
    if metadata_path.is_file():
        try:
            cached_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            cached_metadata = {}
    if metrics_path.is_file() and not reestimate:
        cached = pd.read_csv(metrics_path)
        membership_files_present = all(
            (candidate_dir / f"{configuration_id}_membership_strength.npy").is_file()
            for configuration_id in cached.get(
                "configuration_id", pd.Series(dtype=str)
            ).astype(str)
        )
        cache_has_expected_seed = (
            "random_state" in cached.columns
            and cached["random_state"].astype(int).eq(expected_random_state).all()
        )
        cache_matches_grid = cached_metadata.get("signature") == candidate_signature
        if (
            {"configuration_id", "dbcv_umap"}.issubset(cached.columns)
            and membership_files_present
            and cache_has_expected_seed
            and cache_matches_grid
        ):
            _log_progress(f"[{role}] candidats: cache réutilisé ({metrics_path})")
            return cached.loc[:, ~cached.columns.str.contains("semantic", case=False)]
    dbcv_sample_size = validation_cfg.get("dbcv_sample_size")
    tasks = [
        {
            "index": index,
            "role": role,
            "configuration_id": _configuration_id(role, index),
            "params": params,
            "embeddings": role_embeddings,
            "accident_ids": role_units["_accident_id"].astype(str).to_numpy(),
            "random_state": expected_random_state,
            "config": config,
            "dbcv_sample_size": dbcv_sample_size,
        }
        for index, params in enumerate(plan)
    ]
    _log_progress(
        f"[{role}] candidats: démarrage de {len(tasks)} configurations "
        f"avec {resolve_n_workers(config)} workers"
    )
    results = _parallel_map(
        _evaluate_candidate_task,
        tasks,
        config,
        progress_label=f"{role} candidats",
    )
    rows: list[dict[str, Any]] = []
    for result in sorted(results, key=lambda item: int(item["index"])):
        configuration_id = str(result["configuration_id"])
        labels = result["labels"]
        reduced = result["reduced"]
        membership_strength = result["membership_strength"]
        np.save(
            candidate_dir / f"{configuration_id}_labels.npy", labels.astype(np.int32)
        )
        np.save(
            candidate_dir / f"{configuration_id}_membership_strength.npy",
            membership_strength.astype(np.float32),
        )
        np.save(
            candidate_dir / f"{configuration_id}_cluster_space.npy",
            reduced.astype(np.float32),
        )
        rows.append(
            {
                "role": role,
                "configuration_id": configuration_id,
                **result["params"],
                **result["metrics"],
                "dbcv_umap": result["dbcv_umap"],
                "dbcv_space": result["dbcv_umap"],
                "dbcv_metric": (_cluster_space_settings(config)[1]),
                "cluster_space": _cluster_space_settings(config)[0],
                "dbcv_n_units": result["dbcv_n_units"],
                "random_state": result["random_state"],
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(metrics_path, index=False)
    _log_progress(f"[{role}] candidats: terminé ({len(result)} configurations)")
    metadata_path.write_text(
        json.dumps(
            {
                "version": "discovery_candidates_v2_grid_signature",
                "role": role,
                "n_candidates": len(result),
                "n_workers": resolve_n_workers(config),
                "signature": candidate_signature,
                "random_state": expected_random_state,
                "parameter_plan": plan,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


def _best_jaccard(
    reference: np.ndarray, candidate: np.ndarray, reference_label: int
) -> float:
    """Best-match Jaccard of one reference cluster against all non-noise candidate clusters.

    Reference and candidate label arrays must be aligned on the same factual units
    (same length, same row order). HDBSCAN noise (``-1``) is never used as a match
    target; reference members that are noise under the candidate remain in the
    reference set and therefore stay in the Jaccard denominator.
    """
    reference = np.asarray(reference)
    candidate = np.asarray(candidate)
    if reference.shape != candidate.shape:
        raise ValueError(
            "Jaccard alignment error: reference and candidate label vectors differ "
            f"in shape ({reference.shape} vs {candidate.shape}). "
            "Seed sensitivity must reuse the same role corpus/order as the reference partition."
        )
    reference_set = set(np.flatnonzero(reference == reference_label).tolist())
    if not reference_set:
        return 0.0
    best = 0.0
    for label in np.unique(candidate[candidate >= 0]):
        candidate_set = set(np.flatnonzero(candidate == label).tolist())
        union = reference_set | candidate_set
        if union:
            best = max(best, len(reference_set & candidate_set) / len(union))
    return float(best)


def _aggregate_resampling_stability(
    theme_frame: pd.DataFrame,
    *,
    n_repetitions: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate factor-level mean Jaccard and observability into configuration S_R."""
    if theme_frame.empty:
        empty_theme = pd.DataFrame(
            columns=[
                "role",
                "configuration_id",
                "cluster_label",
                "theme_stability",
                "observability",
                "n_observable_reps",
                "n_repetitions",
            ]
        )
        empty_summary = pd.DataFrame(
            columns=[
                "role",
                "configuration_id",
                "stability",
                "n_themes",
                "n_repetitions",
            ]
        )
        return empty_theme, empty_summary

    observable = theme_frame.loc[
        theme_frame["n_reference_units"].astype(int) > 0
    ].copy()
    if observable.empty:
        empty_theme = pd.DataFrame(
            columns=[
                "role",
                "configuration_id",
                "cluster_label",
                "theme_stability",
                "observability",
                "n_observable_reps",
                "n_repetitions",
            ]
        )
        empty_summary = pd.DataFrame(
            columns=[
                "role",
                "configuration_id",
                "stability",
                "n_themes",
                "n_repetitions",
            ]
        )
        return empty_theme, empty_summary

    theme_summary = observable.groupby(
        ["role", "configuration_id", "cluster_label"], as_index=False
    ).agg(
        theme_stability=("best_jaccard", "mean"),
        n_observable_reps=("repetition", "nunique"),
    )
    theme_summary["n_repetitions"] = int(n_repetitions)
    theme_summary["observability"] = theme_summary["n_observable_reps"] / float(
        max(1, n_repetitions)
    )
    theme_frame = theme_frame.merge(
        theme_summary[
            [
                "role",
                "configuration_id",
                "cluster_label",
                "theme_stability",
                "observability",
                "n_observable_reps",
                "n_repetitions",
            ]
        ],
        on=["role", "configuration_id", "cluster_label"],
        how="left",
    )
    summary = theme_summary.groupby(["role", "configuration_id"], as_index=False).agg(
        stability=("theme_stability", "mean"),
        n_themes=("cluster_label", "nunique"),
    )
    summary["n_repetitions"] = int(n_repetitions)
    return theme_frame, summary


def evaluate_resampling_stability(
    role: str,
    units: pd.DataFrame,
    embeddings: np.ndarray,
    config: Mapping[str, Any],
    output_dir: Path,
    candidates: pd.DataFrame,
    *,
    reestimate: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Refit each candidate on grouped accident subsamples and compute clusterwise Jaccard."""
    role_mask = units["_role"].eq(role).to_numpy()
    role_units = units.loc[role_mask].reset_index(drop=True)
    role_embeddings = np.asarray(embeddings[role_mask])
    validation_cfg = _validation_config(config)
    role_dir = _discovery_role_dir(output_dir, role)
    role_dir.mkdir(parents=True, exist_ok=True)
    theme_path = role_dir / "stability_theme.csv"
    summary_path = role_dir / "stability_summary.csv"
    n_repetitions = int(validation_cfg["n_resampling"])
    fraction = float(validation_cfg["resampling_fraction"])
    random_state = int(validation_cfg["random_state"])
    candidate_columns = [
        "configuration_id",
        *[key for key in PARAMETER_KEYS if key in candidates.columns],
    ]
    candidate_signature = hashlib.sha256(
        pd.util.hash_pandas_object(
            candidates.loc[:, candidate_columns].reset_index(drop=True), index=True
        )
        .to_numpy(dtype=np.uint64)
        .tobytes()
    ).hexdigest()
    stability_metadata_path = role_dir / "stability_metadata.json"
    expected_stability_metadata = {
        "version": "mean_sr_observability_v3_candidate_signature",
        "random_state": random_state,
        "n_repetitions": n_repetitions,
        "resampling_fraction": fraction,
        "candidate_signature": candidate_signature,
        "n_candidates": int(len(candidates)),
        "aggregation": "mean_over_observable_replicates",
        "cluster_space": _cluster_space_settings(config)[0],
        "random_state_policy": "fixed_primary_seed_during_resampling",
    }
    cached_stability_metadata = {}
    if stability_metadata_path.is_file():
        try:
            cached_stability_metadata = json.loads(
                stability_metadata_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            cached_stability_metadata = {}
    if (
        theme_path.is_file()
        and summary_path.is_file()
        and cached_stability_metadata == expected_stability_metadata
        and not reestimate
    ):
        _log_progress(f"[{role}] resampling: cache réutilisé ({summary_path})")
        return pd.read_csv(theme_path), pd.read_csv(summary_path)
    candidate_dir = role_dir / "candidate_partitions"
    all_tasks: list[dict[str, Any]] = []
    candidates = candidates.reset_index(drop=True)
    for _, candidate in candidates.iterrows():
        configuration_id = str(candidate["configuration_id"])
        labels_path = candidate_dir / f"{configuration_id}_labels.npy"
        reference = np.load(labels_path).astype(int)
        params = {
            key: _to_python_value(candidate[key])
            for key in PARAMETER_KEYS
            if key in candidate.index
        }
        reference_clusters = [
            int(label) for label in np.unique(reference) if label >= 0
        ]
        for repetition in range(n_repetitions):
            rng = np.random.default_rng(
                random_state + ROLE_RANK[role] * 10000 + repetition
            )
            selected_accidents = _sample_accidents(role_units, fraction, rng)
            selected_indices = np.flatnonzero(
                role_units["_accident_id"].isin(selected_accidents).to_numpy()
            )
            if len(selected_indices) < 3:
                continue
            all_tasks.append(
                {
                    "role": role,
                    "configuration_id": configuration_id,
                    "repetition": repetition,
                    "reference_path": str(labels_path),
                    "reference_clusters": reference_clusters,
                    "selected_indices": selected_indices,
                    "params": params,
                    "embeddings": role_embeddings,
                    "random_state": random_state,
                    "config": config,
                }
            )
    _log_progress(
        f"[{role}] resampling: démarrage de {n_repetitions} réplications "
        f"pour {len(candidates)} configurations ({len(all_tasks)} tâches)"
    )
    task_results = _parallel_map(
        _evaluate_stability_task,
        all_tasks,
        config,
        progress_label=f"{role} resampling",
    )
    all_rows = [row for task_rows in task_results for row in task_rows]
    theme_frame = pd.DataFrame(all_rows)
    theme_frame, summary = _aggregate_resampling_stability(
        theme_frame, n_repetitions=n_repetitions
    )
    theme_frame.to_csv(theme_path, index=False)
    summary.to_csv(summary_path, index=False)
    stability_metadata_path.write_text(
        json.dumps(expected_stability_metadata, indent=2), encoding="utf-8"
    )
    _log_progress(
        f"[{role}] resampling: terminé ({len(summary)} résumés, "
        f"{len(all_tasks)} tâches)"
    )
    return theme_frame, summary


def materialize_selected_partition(
    role: str,
    units: pd.DataFrame,
    configuration_id: str,
    output_dir: Path,
    theme_stability: pd.DataFrame | None = None,
    cluster_space_name: str = "umap",
) -> None:
    """Copy the selected candidate artifacts into discovery/<role>/selected/."""
    role_dir = _discovery_role_dir(output_dir, role)
    candidate_dir = role_dir / "candidate_partitions"
    selected_dir = role_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    labels_path = candidate_dir / f"{configuration_id}_labels.npy"
    strength_path = candidate_dir / f"{configuration_id}_membership_strength.npy"
    space_path = candidate_dir / f"{configuration_id}_cluster_space.npy"
    if not space_path.is_file():
        # Backward compatibility for discovery runs created before the generic
        # cluster-space artifact name was introduced.
        space_path = candidate_dir / f"{configuration_id}_umap.npy"
    if not labels_path.is_file() or not strength_path.is_file():
        raise FileNotFoundError(
            f"Missing candidate artifacts for {role}/{configuration_id}"
        )
    labels = np.load(labels_path).astype(np.int32)
    strengths = np.load(strength_path).astype(np.float32)
    np.save(selected_dir / "labels.npy", labels)
    np.save(selected_dir / "membership_strength.npy", strengths)
    if space_path.is_file():
        np.save(
            selected_dir / f"{cluster_space_name}.npy",
            np.load(space_path).astype(np.float32),
        )

    role_units = units.loc[units["_role"].eq(role)].reset_index(drop=True)
    if len(role_units) != len(labels):
        raise ValueError(f"Label/unit mismatch for {role}/{configuration_id}")
    assignments = role_units[["_accident_id", "_fact_id", "_text"]].copy()
    assignments.rename(
        columns={
            "_accident_id": "accident_id",
            "_fact_id": "fact_id",
            "_text": "sentence",
        },
        inplace=True,
    )
    assignments["role"] = role
    assignments["configuration_id"] = configuration_id
    assignments["topic_id"] = [
        f"{role}_{int(label):03d}" if int(label) >= 0 else "" for label in labels
    ]
    assignments["membership_strength"] = strengths
    assignments.to_csv(selected_dir / "topic_assignments.csv", index=False)

    stability_lookup = {}
    observability_lookup = {}
    if theme_stability is not None and not theme_stability.empty:
        selected_themes = theme_stability[
            theme_stability["configuration_id"].astype(str).eq(str(configuration_id))
        ]
        if "theme_stability" in selected_themes.columns:
            stability_lookup = {
                int(row["cluster_label"]): float(row["theme_stability"])
                for _, row in selected_themes.drop_duplicates(
                    "cluster_label"
                ).iterrows()
            }
        if "observability" in selected_themes.columns:
            observability_lookup = {
                int(row["cluster_label"]): float(row["observability"])
                for _, row in selected_themes.drop_duplicates(
                    "cluster_label"
                ).iterrows()
            }
    topic_rows = []
    for label in sorted(int(value) for value in np.unique(labels) if int(value) >= 0):
        mask = labels == label
        topic_rows.append(
            {
                "topic_id": f"{role}_{label:03d}",
                "role": role,
                "configuration_id": configuration_id,
                "cluster_label": label,
                "n_units": int(mask.sum()),
                "n_accidents": int(role_units.loc[mask, "_accident_id"].nunique()),
                "theme_stability": stability_lookup.get(label, np.nan),
                "observability": observability_lookup.get(label, np.nan),
            }
        )
    pd.DataFrame(topic_rows).to_csv(selected_dir / "topics.csv", index=False)
    (selected_dir / "selection_metadata.json").write_text(
        json.dumps(
            {
                "version": "pareto_tchebycheff_stability_tiebreak_selected_partition_v2",
                "role": role,
                "configuration_id": configuration_id,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def read_embeddings(
    path: Path, fact_ids: set[int], id_col: str, prefix: str
) -> tuple[np.ndarray, np.ndarray]:
    header = pd.read_csv(path, nrows=0).columns
    dims = [c for c in header if c.startswith(prefix)]
    if not dims:
        raise SystemExit(f"No column starting with {prefix!r} in {path}")
    ids, blocks = [], []
    for chunk in pd.read_csv(
        path,
        usecols=[id_col, *dims],
        chunksize=2000,
        dtype={c: np.float32 for c in dims},
    ):
        chunk = chunk[chunk[id_col].isin(fact_ids)]
        if len(chunk):
            ids.append(chunk[id_col].to_numpy())
            blocks.append(chunk[dims].to_numpy(dtype=np.float32))
    ids = np.concatenate(ids)
    if len(np.unique(ids)) != len(ids):
        raise SystemExit("Duplicated fact_id in the embedding file")
    X = np.vstack(blocks)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return ids, X
