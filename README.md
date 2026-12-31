# scPertEcho

scPertEcho predicts how perturbing a gene changes expression in a cell population. It uses the control cells in that population, gene features and responses to the same perturbation in other settings. For targets without a matching source measurement, the model predicts from the target features and the control state.

The PyTorch package includes one trained model, ten prepared panels and a shared gene feature dictionary. It runs on CPU without a network connection after installation.

## Install and predict

From the source directory, run the following commands. The tested environment uses Python 3.11, NumPy 1.26.4 and PyTorch 2.6.0.

```sh
python -m pip install .
scpertecho list
scpertecho predict --context iPSC --output ips_responses.npz
scpertecho select ips_responses.npz --budget 8
```

The example predicts 20 perturbations in induced pluripotent stem cells. Each row contains the change from the matched control for 5,647 readout genes. Positive values indicate increased log expression. The selection command starts with the two most widely separated predictions. Each additional target maximizes the distance to the closest selected response. This gives a set of targets with distinct predicted responses.

To use the model from Python, load it once and reuse it across panels.

```python
from scpertecho import load_model, predict_context, select_panel

network = load_model()
out = predict_context("iPSC", network)
print(out["response"].shape)                 # (20, 5647)
print(out["target_names"][:3].tolist())      # ['FECH', 'RAB7A', 'SQLE']
selected = select_panel(out["response"], out["target_ids"], budget=8)
print(out["target_names"][selected])
```

The Python result and the saved NumPy archive have the same fields. Read a saved file with `np.load("ips_responses.npz", allow_pickle=False)`.

| Field | Meaning |
| --- | --- |
| `response` | Predicted expression changes, with targets in rows and readout genes in columns |
| `target_ids`, `target_names` | Ensembl identifiers and gene symbols in row order |
| `gene_names` | Ensembl gene identifiers in column order |
| `source_count` | Number of compatible earlier measurements for each target |
| `source_reference` | Training-derived mean response for each readout gene |

## Included inputs

| Context | Cell population | Targets | Readout genes |
| --- | --- | ---: | ---: |
| `H1_definitive_endoderm` | Definitive endoderm derived from H1 embryonic stem cells | 43 | 5,647 |
| `primed`, `naive` | Primed and naive hPES10 embryonic stem cells | 37 each | 5,647 |
| `iPSC`, `day7neuron` | Induced pluripotent stem cells and day 7 neurons | 20 each | 5,647 |
| `K562` | Chronic myeloid leukemia cells | 60 | 5,647 |
| `jurkat` | Jurkat T-cell leukemia cells | 25 | 5,647 |
| `CD4_donor_1`, `CD4_donor_2`, `CD4_donor_3` | Primary CD4 T cells from three donors | 48 each | 9,983 |

Each input combines control features and source measurements. Destination perturbation outcomes are held out. Directly targeted genes are excluded from the readout axis. The [input guide](docs/inputs.md) describes the prepared arrays required for an additional query.

## Match two measured responses to two candidate genes

From the repository root, try the synthetic CSV example.

```sh
scpertecho match \
  --forecasts examples/matching/forecasts.csv \
  --observed examples/matching/observations.csv \
  --panel examples/matching/panel.csv \
  --exclude examples/matching/screen_targets.csv
```

The example assigns candidate A to sample 2 and candidate B to sample 1. The two profile files have a `sample_id` column and one expression-change column per gene. The two gene lists use the heading `canonical_gene`. The program aligns columns by gene identifier, removes the listed target genes and compares the total squared error of both assignments. Exact ties return a null assignment.

For an eight-target evaluation, pass two aligned arrays to `score_profiles(predictions, observations)`. Each array must have the same eight targets in row order and the same downstream genes in column order. The function reports pair accuracy and eight-way accuracy in percent, mean Pearson correlation across genes and mean squared error. Eight-way matching centers each set of eight profiles before computing cosine similarities.

## Reproduce and check

```sh
scpertecho verify
python -m unittest discover -s tests
python examples/benchmark.py --check
```

The first command checks the model and input files and runs numerical prediction checks on every included panel. The tests and benchmark use files in the source distribution. The benchmark compares predictions with independent readouts for the seven cell states and evaluates the spacing of selected panels against random selection.

For a fully offline installation with NumPy, PyTorch, setuptools and wheel already available, use `python -m pip install --no-index --no-build-isolation --no-deps .` in the source directory. The command `python -m scpertecho` also works in place of `scpertecho`.
