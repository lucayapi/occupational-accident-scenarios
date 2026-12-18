# Analysis code for *A statistical framework for identifying recurrent occupational accident scenarios from narratives*

The archive contains the analysis code for selecting the clustering specification, measuring stability, building the expert-grouped component matrix, and fitting the theme dictionary and Bayesian network. The original numerical routines were retained. File paths and command-line inputs were adapted for a standalone archive.

## Installation

Use Python 3.10. Run commands from the directory containing this README.

```sh
python -m pip install -r requirements.txt
```

The example runs on a CPU. The first UMAP fit may take longer because Numba compiles its numerical routines.

## Run the fictitious example

The generator creates 120 fictitious accidents with two components per role. It uses no accident data from the study. The small example checks that the scripts run and shows the required file formats.

```sh
python make_example.py
python select_clusters.py --config example/clustering.yaml --units example/units.csv --embeddings example/embeddings.csv --output example/discovery
python component_reproducibility.py --source-run example/reference --grouping example/grouping.csv --embeddings example/embeddings.csv --output-dir example/stability --n-resampling 2 --workers 1
python build_expert_component_matrix.py --source-run example/reference --grouping example/grouping.csv --definitions example/definitions.csv --output-dir example/matrix
python diagnostics.py --source example/matrix --sets example/sets.json --output example/diagnostics
python run_network_from_matrix.py --source-run example/matrix --config example/network.yaml --output-dir example/network
python -m theme_dictionary.run --config settings/theme_dictionary.yaml --source-run example/matrix --run-dir example/tdm --k 3
python -m theme_dictionary.bootstrap --config settings/theme_dictionary.yaml --source-run example/matrix --output-dir example/tdm_bootstrap --replicates 2 --k 3
```

The fictitious reference grouping is generated alongside the data. A study grouping is supplied by the expert after inspecting the selected clustering. It is an input to the matrix and stability scripts.

## Run with study inputs

With authorized access to the study files, point the commands below to the original inputs. The archive contains no real narratives, factual units, embeddings, accident identifiers, record-level outputs, or real accident-by-component matrix. Some scripts save record-level outputs when run on the study inputs.

To reconstruct the building construction and masonry subset from the full annotated input and the accident-to-family table, run `build_gold_v3_families.py --family "Building construction and masonry"` with the appropriate input paths. `export_unit_embeddings.py` reproduces the Qwen encoding step. It requires the model weights and, in a separate environment, the study versions of PyTorch (2.5.1), Transformers (4.51.3) and Sentence Transformers (3.4.1). The study command used `--model Qwen/Qwen3-Embedding-4B --max-seq-length 256 --batch-size 32`. The fictitious example provides its own vectors and runs without those dependencies.

| Study step | Input and output |
|---|---|
| Clustering specification | `select_clusters.py` takes the annotated factual-unit table and aligned embeddings. `settings/clustering.yaml` describes the column names and the candidate grid. Each role's output includes the DBCV and subsampling stability criteria, the Pareto selection and the selected assignments. |
| Component stability | `component_reproducibility.py` takes the selected run, the expert grouping and the embeddings. Use `--seed 42 --n-resampling 10` for the subsamples used during selection, and `--seed 20261216 --n-resampling 20` for the independent check. The output contains cluster and component Jaccard summaries. |
| Matrix | `build_expert_component_matrix.py` takes the selected run, the expert grouping and the component definitions. Its matrix has one row per accident and one binary column per component. The factor dictionary matches these columns to the role and display label. |
| Bayesian network | `run_network_from_matrix.py` takes the curated matrix directory, including its manifests. `settings/network.yaml` gives the parent limit, support threshold, bootstrap seed and 100 replicates. The outputs include the selected graph, conditional probabilities, scenario catalogue and bootstrap frequencies. |
| Theme dictionary | `theme_dictionary.run` searches the dictionary and `theme_dictionary.bootstrap` repeats the search on accident resamples. `settings/theme_dictionary.yaml` describes the available support-20, larger-budget configuration. The archived full-search configuration and logs for the historical 119-component fit were unavailable. Repeating the search with the supplied configuration is a new run. |
| Numerical checks | `diagnostics.py` refits the published theme dictionary, evaluates truncation and theme deletion, runs five-fold network validation and computes the support and lift baselines. `settings/published_sets.json` contains the component sets from the published tables, in table order. These checks use the frozen component matrix. |

Example commands for the diagnostics and the two model fits, assuming that `inputs/matrix` is the documented study matrix directory:

```sh
python diagnostics.py --source inputs/matrix --output output/diagnostics
python run_network_from_matrix.py --source-run inputs/matrix --config settings/network.yaml --output-dir output/network
python -m theme_dictionary.bootstrap --config settings/theme_dictionary.yaml --source-run inputs/matrix --output-dir output/tdm_bootstrap --replicates 100 --seed 20261124 --k 3
```
