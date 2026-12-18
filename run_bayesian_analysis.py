"""Bayesian network fitting and accident-level bootstrap."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from network_analysis import (
    ROLES,
    bn_joint_probabilities,
    cpt_jeffreys,
    fit_exact_bn,
    fit_greedy_bn,
    scenario_candidates,
    summarize_scenarios,
)

HERE = Path(__file__).resolve().parent


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _scenario_catalog_audit(candidates, matrix):
    if candidates.empty:
        return {
            "n_accidents": len(matrix),
            "n_candidates": 0,
            "n_accidents_with_any_candidate": 0,
            "candidate_catalog_coverage": 0.0,
        }, []
    covered = np.zeros(len(matrix), dtype=bool)
    exact_groups = {}
    for row in candidates.to_dict("records"):
        factors = str(row["factor_ids"]).split(" | ")
        matched = matrix[factors].all(axis=1).to_numpy(dtype=bool)
        covered |= matched
        signature = tuple(np.flatnonzero(matched).tolist())
        exact_groups.setdefault(signature, []).append(row)
    redundancy = []
    for signature, group in exact_groups.items():
        if len(group) < 2:
            continue
        representative = sorted(
            group, key=lambda item: (-int(item["n_factors"]), str(item["scenario_id"]))
        )[0]
        redundancy.append(
            {
                "n_accidents": len(signature),
                "candidate_catalog_coverage": (
                    len(signature) / len(matrix) if len(matrix) else 0.0
                ),
                "n_equivalent_candidates": len(group),
                "representative_by_maximum_specificity": representative["scenario_id"],
                "scenario_ids": " | ".join(
                    sorted(str(item["scenario_id"]) for item in group)
                ),
            }
        )
    summary = {
        "n_accidents": len(matrix),
        "n_candidates": len(candidates),
        "n_accidents_with_any_candidate": int(covered.sum()),
        "candidate_catalog_coverage": float(covered.mean()) if len(covered) else 0.0,
        "n_exact_redundancy_groups": len(redundancy),
        "n_candidates_in_exact_redundancy_groups": sum(
            int(x["n_equivalent_candidates"]) for x in redundancy
        ),
    }
    return summary, redundancy


def run_network(matrix, role_map, config, output):
    net = config["network"]
    alpha = float(net["jeffreys_alpha"])
    parents, edges, score = fit_exact_bn(matrix, role_map, int(net["max_parents"]))
    candidates = scenario_candidates(
        matrix, role_map, edges, min_count=int(net["scenario_min_count"])
    )
    candidates.to_csv(output / "scenario_candidates.csv", index=False)
    sensitivity = (
        scenario_candidates(
            matrix,
            role_map,
            edges,
            min_count=int(net["scenario_min_count"]),
            two_b=True,
        )
        if net.get("scenario_two_b_sensitivity", True)
        else pd.DataFrame()
    )
    sensitivity.to_csv(output / "scenarios_two_B_sensitivity.csv", index=False)
    summary, redundancy = _scenario_catalog_audit(candidates, matrix)
    (output / "scenario_catalog_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        redundancy,
        columns=[
            "n_accidents",
            "candidate_catalog_coverage",
            "n_equivalent_candidates",
            "representative_by_maximum_specificity",
            "scenario_ids",
        ],
    ).to_csv(output / "scenario_exact_redundancy.csv", index=False)
    results = {}
    for label, fit_result in [
        ("primary", (parents, edges, score)),
        (
            "within_role_sensitivity",
            fit_greedy_bn(matrix, role_map, int(net["max_parents"])),
        ),
    ]:
        parents, edges, score = fit_result
        cpts, cpttable = cpt_jeffreys(matrix, parents, alpha)
        prefix = output / label
        prefix.mkdir(exist_ok=True)
        spec = {
            "model": "observed-factor Bayesian network",
            "latent_variable": False,
            "structure_method": (
                "exact decomposable local BIC"
                if label == "primary"
                else "greedy BIC edge addition with DAG cycle checks"
            ),
            "allowed_role_arcs": [
                ["A0", "A1"],
                ["A0", "B"],
                ["A0", "C"],
                ["A1", "B"],
                ["A1", "C"],
                ["B", "C"],
            ],
            "within_role_arcs_allowed": label != "primary",
            "maximum_direct_parents": int(net["max_parents"]),
            "CPT_prior": f"Beta({alpha},{alpha})",
            "interpretation": "statistical dependence; not causal effects",
        }
        (prefix / "model_specification.json").write_text(
            json.dumps(spec, indent=2), encoding="utf-8"
        )
        pd.DataFrame(edges, columns=["parent", "child"]).to_csv(
            prefix / "edges.csv", index=False
        )
        score.to_csv(prefix / "local_scores.csv", index=False)
        cpttable.to_csv(prefix / "cpts_jeffreys.csv", index=False)
        if label == "primary":
            descriptive = summarize_scenarios(candidates, matrix)
            probs = bn_joint_probabilities(
                candidates,
                list(matrix.columns),
                parents,
                cpts,
                edges,
                n_sim=int(net["scenario_mc_draws"]),
                seed=int(config["clustering_selection"]["random_state"]),
            )
            descriptive = descriptive.merge(probs, on="scenario_id", how="left")
            descriptive.to_csv(prefix / "scenario_descriptive_results.csv", index=False)
            results[label] = (parents, edges, cpts, candidates)
        else:
            results[label] = (parents, edges, cpts, pd.DataFrame())
    bootstrap(matrix, role_map, results["primary"][3], config, output)


def _bootstrap_replicate(task):
    """Run one independently seeded accident bootstrap; safe for loky workers."""
    b = int(task["replicate"])
    values = task["values"]
    names = task["names"]
    rng = np.random.default_rng(int(task["bootstrap_seed"]) + b)
    boot = pd.DataFrame(
        values[rng.integers(0, len(values), len(values))], columns=names
    )
    roles = task["role_map"]
    parents, edges, _ = fit_exact_bn(boot, roles, int(task["max_parents"]))
    found = scenario_candidates(boot, roles, edges, min_count=int(task["min_count"]))
    cpts, _ = cpt_jeffreys(boot, parents, float(task["alpha"]))
    probabilities = {}
    candidates = task["candidates"]
    if candidates:
        probs = bn_joint_probabilities(
            pd.DataFrame(candidates),
            names,
            parents,
            cpts,
            edges,
            n_sim=int(task["n_sim"]),
            seed=int(task["bootstrap_seed"]) + b,
        )
        probabilities = {
            str(r["scenario_id"]): float(r["bn_joint_probability_mc"])
            for r in probs.to_dict("records")
        }
    return {
        "replicate": b,
        "edges": [list(e) for e in edges],
        "selected_scenarios": found.get("scenario_id", pd.Series(dtype=str))
        .astype(str)
        .tolist(),
        "scenario_probabilities": probabilities,
    }


def bootstrap(matrix, role_map, base_candidates, config, output):
    from joblib import Parallel, delayed

    nrep = int(config["network"]["bootstrap_replicates"])
    seed = int(config["network"]["bootstrap_seed"])
    worker_dir = output / "bootstrap_replicates"
    worker_dir.mkdir(exist_ok=True)
    values = matrix.to_numpy(dtype=np.int8)
    names = list(matrix.columns)
    signature_payload = {
        "matrix_sha256": hashlib.sha256(values.tobytes()).hexdigest(),
        "names": names,
        "roles": dict(role_map),
        "replicates": nrep,
        "seed": seed,
        "max_parents": int(config["network"]["max_parents"]),
        "min_count": int(config["network"]["scenario_min_count"]),
        "alpha": float(config["network"]["jeffreys_alpha"]),
        "n_sim": min(5000, int(config["network"]["scenario_mc_draws"])),
        "scenario_ids": base_candidates.get("scenario_id", pd.Series(dtype=str))
        .astype(str)
        .tolist(),
        "network_code_sha256": sha256(HERE / "network_analysis.py"),
        "runner_code_sha256": sha256(HERE / "run_bayesian_analysis.py"),
    }
    signature = hashlib.sha256(
        json.dumps(signature_payload, sort_keys=True).encode()
    ).hexdigest()
    state_path = output / "bootstrap_state.json"
    try:
        old = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        old = {}
    if old.get("signature") != signature:
        for path in worker_dir.glob("replicate_*.json"):
            path.unlink()
    state_path.write_text(
        json.dumps(
            {"signature": signature, "requested": nrep, "completed": 0}, indent=2
        ),
        encoding="utf-8",
    )
    results = {}
    for path in worker_dir.glob("replicate_*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            results[int(row["replicate"])] = row
        except (OSError, json.JSONDecodeError, KeyError, ValueError):
            path.unlink(missing_ok=True)
    pending = [b for b in range(nrep) if b not in results]
    tasks = [
        {
            "replicate": b,
            "values": values,
            "names": names,
            "role_map": dict(role_map),
            "bootstrap_seed": seed,
            "max_parents": int(config["network"]["max_parents"]),
            "min_count": int(config["network"]["scenario_min_count"]),
            "alpha": float(config["network"]["jeffreys_alpha"]),
            "n_sim": signature_payload["n_sim"],
            "candidates": base_candidates.reindex(
                columns=["scenario_id", "factor_ids"]
            ).to_dict("records"),
        }
        for b in pending
    ]
    workers = (
        int(config.get("parallel", {}).get("n_workers", 1))
        if config["network"].get("bootstrap_parallel", True)
        else 1
    )
    backend = str(config.get("parallel", {}).get("backend", "loky"))
    print(
        f"[bootstrap] {len(results)} cached; running {len(pending)} replicates with {workers} workers",
        flush=True,
    )

    def completed_iterator():
        if workers <= 1:
            yield from (_bootstrap_replicate(task) for task in tasks)
        else:
            yield from Parallel(
                n_jobs=workers,
                backend=backend,
                batch_size=1,
                verbose=0,
                return_as="generator_unordered",
                max_nbytes="10M",
                mmap_mode="r",
            )(delayed(_bootstrap_replicate)(task) for task in tasks)

    iterator = completed_iterator()
    try:
        from tqdm.auto import tqdm

        if config.get("clustering_selection", {}).get("show_progress", True):
            iterator = tqdm(
                iterator, total=len(pending), desc="BN bootstrap", unit="replicate"
            )
    except ImportError:
        pass
    for row in iterator:
        b = int(row["replicate"])
        path = worker_dir / f"replicate_{b:04d}.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(row, separators=(",", ":")), encoding="utf-8")
        tmp.replace(path)
        results[b] = row
        (output / "bootstrap_progress.json").write_text(
            json.dumps({"completed": len(results), "requested": nrep}), encoding="utf-8"
        )
    if len(results) != nrep:
        raise RuntimeError(
            f"Only {len(results)}/{nrep} bootstrap replicates are available"
        )
    edge_hits = {}
    scenario_hits = {s: 0 for s in base_candidates.get("scenario_id", [])}
    prob_sums = {s: 0.0 for s in scenario_hits}
    for b in range(nrep):
        row = results[b]
        for edge in row["edges"]:
            edge = tuple(edge)
            edge_hits[edge] = edge_hits.get(edge, 0) + 1
        found = set(row["selected_scenarios"])
        for sid in scenario_hits:
            scenario_hits[sid] += int(sid in found)
        for sid, value in row["scenario_probabilities"].items():
            prob_sums[sid] += float(value)
    possible = []
    order = {r: i for i, r in enumerate(ROLES)}
    for p in role_map:
        for c in role_map:
            if p != c and order[role_map[p]] < order[role_map[c]]:
                possible.append((p, c))
    pd.DataFrame(
        [
            {
                "parent": p,
                "child": c,
                "selection_frequency": edge_hits.get((p, c), 0) / nrep,
                "selected_in": edge_hits.get((p, c), 0),
                "replicates": nrep,
            }
            for p, c in possible
        ]
    ).to_csv(output / "bootstrap_edge_stability.csv", index=False)
    pd.DataFrame(
        [
            {
                "scenario_id": s,
                "selection_frequency": scenario_hits[s] / nrep,
                "mean_bn_probability": prob_sums[s] / nrep,
                "replicates": nrep,
            }
            for s in scenario_hits
        ]
    ).to_csv(output / "bootstrap_scenario_stability.csv", index=False)
    state_path.write_text(
        json.dumps(
            {
                "signature": signature,
                "requested": nrep,
                "completed": nrep,
                "status": "complete",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
