"""Generate fictitious inputs for the code examples."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("example"))
    out = parser.parse_args().output
    source = out / "reference"
    source.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(591)
    accident_ids = [f"example-{i:03d}" for i in range(120)]
    state = rng.integers(0, 2, size=len(accident_ids))
    groups, definitions, embeddings, units = [], [], [], []
    roles = ("A0", "A1", "B", "C")
    for role_index, role in enumerate(roles):
        labels = state ^ (rng.random(len(state)) < 0.25)
        assignments = []
        for i, (accident, label) in enumerate(zip(accident_ids, labels)):
            fact = role_index * len(accident_ids) + i
            sentence = f"Fictitious unit {fact}"
            units.append(
                {
                    "accident_id": accident,
                    "fact_id": fact,
                    "sentence": sentence,
                    "pred_label": role,
                    "pred_ok": True,
                }
            )
            assignments.append(
                {
                    "accident_id": accident,
                    "fact_id": fact,
                    "role": role,
                    "topic_id": f"{role}_{label}",
                    "sentence": sentence,
                }
            )
            vector = rng.normal(0, 0.2, size=6)
            vector[int(label)] += 4
            embeddings.append(
                {
                    "fact_id": fact,
                    "sentence": sentence,
                    **{f"dim_{j}": value for j, value in enumerate(vector)},
                }
            )
        for label in (0, 1):
            component = f"{role}_example_{label}"
            groups.append(
                {
                    "role": role,
                    "cluster_id": f"{role}_{label}",
                    "component_id": component,
                }
            )
            definitions.append(
                {
                    "component_id": component,
                    "role": role,
                    "label_en": component,
                    "label_fr": component,
                    "definition_en": "Fictitious component",
                }
            )

        role_dir = source / "discovery" / role
        selected = role_dir / "selected"
        selected.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(assignments).to_csv(
            selected / "topic_assignments.csv", index=False
        )
        np.save(selected / "labels.npy", labels)
        pd.DataFrame(
            [
                {
                    "configuration_id": f"{role}_example",
                    "selected": True,
                    "stability": np.nan,
                    "umap_n_neighbors": 8,
                    "umap_n_components": 2,
                    "umap_min_dist": 0.1,
                    "hdbscan_min_cluster_size": 5,
                    "hdbscan_min_samples": 3,
                    "hdbscan_cluster_selection_method": "leaf",
                }
            ]
        ).to_csv(role_dir / "selection.csv", index=False)

    pd.DataFrame({"accident_id": accident_ids}).to_csv(
        source / "accident_factor_matrix.csv", index=False
    )
    pd.DataFrame(groups).to_csv(out / "grouping.csv", index=False)
    pd.DataFrame(definitions).to_csv(out / "definitions.csv", index=False)
    pd.DataFrame(embeddings).to_csv(out / "embeddings.csv", index=False)
    pd.DataFrame(units).to_csv(out / "units.csv", index=False)

    config = {
        "clustering_selection": {"n_resampling": 2, "resampling_fraction": 0.8},
        "screening": {
            "umap": {"enabled": True, "n_jobs": 1},
            "hdbscan": {"prediction_data": False},
        },
    }
    (source / "config_resolved.yaml").write_text(
        yaml.safe_dump(config), encoding="utf-8"
    )
    selection = {
        "scenarios": [["A0_example_0", "A1_example_0", "B_example_0", "C_example_0"]],
        "themes": [
            ["A0_example_0", "A1_example_0"],
            ["B_example_1", "C_example_1"],
        ],
    }
    (out / "sets.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")

    settings = Path(__file__).resolve().parent / "settings"
    screening = yaml.safe_load(
        (settings / "clustering.yaml").read_text(encoding="utf-8")
    )
    screening["screening"]["umap"].update(n_neighbors=[8, 12], n_components=[2])
    screening["screening"]["hdbscan"].update(min_cluster_size=[5], min_samples=[3])
    screening["clustering_selection"]["n_resampling"] = 2
    (out / "clustering.yaml").write_text(yaml.safe_dump(screening), encoding="utf-8")
    network = yaml.safe_load((settings / "network.yaml").read_text(encoding="utf-8"))
    network["network"].update(bootstrap_replicates=2, scenario_mc_draws=1000)
    network["clustering_selection"]["show_progress"] = False
    (out / "network.yaml").write_text(yaml.safe_dump(network), encoding="utf-8")


if __name__ == "__main__":
    main()
