# scPertEcho

scPertEcho estimates the average change in expression after perturbing one gene in a specified cell population. The [PyTorch implementation](src/scpertecho/network.py) combines gene features, control expression and earlier measurements of the same perturbation. The scoring tools test whether the estimates distinguish the perturbed genes and how closely they track the measured expression changes.

The seven-state benchmark runs with the data included here. For new predictions, request the fitted weights and aligned feature inputs, including the source bank, from the corresponding authors of the paper. The [network guide](docs/network.md) gives a runnable example with synthetic inputs and explains each tensor.

Use **match** for two samples with hidden target labels, **score_profiles** for eight samples with known labels and **reproduce** for the seven-state comparison. The package includes aggregate statistics for scPertEcho and 19 comparison settings. All scoring commands run on a CPU with NumPy.

## Install

Use Python 3.10 or later. Run the examples from the repository root.

```sh
git clone https://github.com/Qiu-Shizheng/scPertEcho.git
cd scPertEcho
python -m venv .venv
source .venv/bin/activate
python -m pip install .
scpertecho --help
```

The same commands are available through `python -m scpertecho`.

## Run the network example

To use the Python inference API, install the optional PyTorch dependency.

```sh
python -m pip install '.[inference]'
python -m unittest discover -s tests -p test_network.py -v
```

The test runs the model on artificial tensors and checks the output shape, the order of requested genes and the handling of a target with no earlier measurement. Follow the [network guide](docs/network.md) to inspect the output. The benchmark commands below use precomputed aggregate statistics and require only the base package.

## Reproduce the main comparison

```sh
scpertecho reproduce --output results
```

Choose a new output folder for each run. The command verifies the checksums of the bundled data, recomputes 100 estimates from seven sets of aggregate statistics and compares each estimate with its reference value at an absolute tolerance of 10⁻⁹. It also evaluates label reassignment, selective matching and the coverage and correlation analyses in Fig. 7. The resulting tables contain all 20 settings.

| Option | Output files | Question |
| --- | --- | --- |
| `--analysis score` | `estimates.csv`, `by_state.csv` | How accurately does each method identify perturbations and predict expression? |
| `--analysis labels` | `Label_summary.csv`, `Label_distribution.csv` | How does accuracy change when measured responses exchange labels within groups of equally covered genes? |
| `--analysis selective` | `Selective_pair_accuracy.csv`, `Selective_pair_accuracy_by_state.csv`, `Shared_pair_subsets.csv` | How accurately does each method identify pairs with distinct predicted responses? |
| `--analysis diagnostics` | `diagnostic_states.csv`, `diagnostic_summary.csv` | How does accuracy vary with prior measurement coverage? How much of the correlation comes from variation between targets? |
| `--analysis all` | All nine tables | Default |

The scPertEcho row in `estimates.csv` should match these rounded values.

| Pair matching | Eight-way identification | Distance ratio | Pearson correlation | Mean squared error |
| ---: | ---: | ---: | ---: | ---: |
| 71.3622% | 30.4386% | 1.18906 | 0.118903 | 0.00301436 |

Pair matching and eight-way identification score the identity of a perturbation. Pearson correlation and mean squared error describe the agreement between individual predicted and measured gene changes. The distance ratio compares the measured separation of eight responses with the average over all pairs in the same cell population. It reflects both response magnitude and differences in the pattern of change.

### Reproduce the Fig. 7 diagnostics

```sh
scpertecho reproduce --analysis diagnostics --output figure7
```

The corresponding Python call is `reproduce("figure7-api", analysis="diagnostics")`. Both tables cover all 20 settings. The summary gives eight-way accuracy for each subgroup, two contributions to Pearson correlation and paired intervals for differences between methods. Each difference equals the scPertEcho estimate minus the estimate for the named comparator. These analyses use the same forecasts and target groups as the main comparison.

## Match two profiles

In this example a different candidate gene was perturbed in each of two cell groups. The column order differs between the two CSVs. The program aligns gene identifiers, removes directly targeted genes and compares the two assignments by total squared error.

```sh
scpertecho match \
  --forecasts examples/matching/forecasts.csv \
  --observed examples/matching/observations.csv \
  --panel examples/matching/panel.csv \
  --exclude examples/matching/screen_targets.csv
```

The example uses invented values. Three downstream genes remain after one exclusion. Candidate A matches sample 2 and candidate B matches sample 1. The direct and swapped costs are 16 and 0. Equal costs give a null assignment and a true tie flag.

For your own data, use signed expression changes from matched controls on the same scale in both tables.

| File | Required columns and rows |
| --- | --- |
| Forecasts | `sample_id` followed by one column per retained gene. Two rows labelled by candidate. |
| Observations | `sample_id` followed by one column per retained gene. Two rows labelled by sample. |
| Panel | A single `canonical_gene` column listing the common genes defined before scoring. |
| Exclusions | A single `canonical_gene` column for all targets of the screening library. A header alone is valid if the panel already excludes every target. |

## Python examples

```python
import numpy as np
from scpertecho import match_profiles, score_profiles, reproduce

result = match_profiles(
    forecasts=[[1, 0, -1], [-1, 0, 1]],
    observed=[[-1, 0, 1], [1, 0, -1]],
    forecast_ids=["candidate-A", "candidate-B"],
    observed_ids=["sample-1", "sample-2"],
    genes=["G1", "G2", "G3"],
    exclude=[],
)
print(result["assignment"])

# Eight aligned profiles with one distinct, nonzero entry per row.
profiles = np.eye(8)
scores = score_profiles(profiles, profiles)
print(scores["eight_way_accuracy_pct"])  # 100.0

# Use a fresh output directory.
tables = reproduce("main-scores", analysis="score")
print([p.name for p in tables])
```

`score_profiles` accepts two finite arrays with eight aligned targets as rows and the same downstream genes as columns. Remove directly targeted genes before calling this function. Each row needs variation across genes for Pearson correlation. The function returns `pair_accuracy_pct`, `eight_way_accuracy_pct`, `pearson` and `mse`. Its scores describe one group of eight targets. The seven-state benchmark averages over 10,000 shared groups in each state.

## Data and tests

See [the benchmark guide](docs/benchmark.md) for study accessions, matrix definitions, tie handling, weighting and the additional checks. The comparison uses aggregate products of fixed forecasts and measured responses. No network access is needed after installation.

```sh
python -m unittest discover -s tests -v
```
