# Seven-state benchmark

Each target–state combination has a measured change in mean expression and a predicted change for each of 20 methods or settings. The comparison covers 242 combinations, 182 distinct targets and 5,647 common downstream genes. Directly targeted genes are excluded from the response readout.

## Populations and public data

| File | State code | Cell population | Targets | Source |
| --- | --- | --- | ---: | --- |
| state1.npz | Adamson_K562 | K562 chronic myeloid leukaemia cells under endoplasmic reticulum stress | 60 | [GSE90546, sample GSM2406681](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM2406681) |
| state2.npz | jurkat | Unstimulated Jurkat T leukaemia cells | 25 | [GSE92872](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92872) |
| state3.npz | primed | Primed hPES10 human embryonic stem cells | 37 | [GSE303158](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE303158) |
| state4.npz | naive | Naive hPES10 human embryonic stem cells | 37 | [GSE303158](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE303158) |
| state5.npz | iPSC | Human induced pluripotent stem cells | 20 | [GSE124703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124703) |
| state6.npz | day7neuron | Day-7 neurons derived from induced pluripotent stem cells | 20 | [GSE124703](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE124703) |
| state7.npz | H1_definitive_endoderm | Definitive endoderm derived from H1 human embryonic stem cells | 43 | [GSE127199](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE127199) |

The 19 comparison settings include three transfer rules and eight predictors evaluated with and without prior measurements of the same target. Where a row names a pretrained representation, it identifies the fitted readout using that representation. The suffix “+ prior measurements” indicates that the readout has access to earlier responses. K562 appears in training and evaluation through separate experiments.

## File contents

[The benchmark folder](../src/scpertecho/benchmark) contains only numeric summaries, gene identifiers and study or method labels. Load the NPZ files using `numpy.load(path, allow_pickle=False)`. Each file has one observation matrix Y and one forecast matrix X per method represented through cross-products. The matrices share the same row order.

| Key | Meaning |
| --- | --- |
| `state`, `experiment`, `genes` | State code, study identifier and number of downstream genes |
| `targets`, `symbols` | Target Ensembl identifiers in ascending order and corresponding symbols |
| `methods` | Ordered list of prediction settings |
| `xx`, `xy`, `yy` | XXᵀ, XYᵀ and YYᵀ. The first axis in xx and xy indexes methods. Rows of xy index predictions, columns index measurements. |
| `sums` | Sums of each profile across genes. The first row gives measured sums. The following rows correspond to methods. |
| `predicted_distances`, `measured_distances` | Within-state Euclidean distances calculated before conversion to summary statistics |
| `pair_contrasts` | Inner products between predicted and observed differences for each pair in upper-triangle order with the diagonal excluded |
| `panels` | 10,000 shared groups of eight distinct targets, stored as zero-based indices |

The files contain no cell-level expression matrices. The scorer uses the archived distances and contrasts to preserve exact ties. It checks the derived estimates against `expected.csv` after calculating all five outcomes. `Blocks.csv` identifies groups of targets with identical sets of prior source screens and evaluation states. `SHA256SUMS` records the hashes of the ten input files.

## Scoring

**Pair matching.** For each of the 4,685 within-state pairs, the sign of the inner product between predicted and measured response differences determines which assignment has lower squared error. A positive value earns one point, zero earns half a point and a negative value earns zero.

**Eight-way identification.** Subtract the mean predicted profile across the eight candidates from each prediction. Repeat for the measurements. For each measured response independently, identify the prediction with the highest cosine similarity. A correct label among k tied top labels earns 1/k. The scorer treats a zero-length profile as having zero similarity. Ties use an absolute tolerance of 10⁻¹⁰. Pair matching and identification are reported in percent.

**Distance ratio.** For the precomputed prediction distances, the archived comparison starts with the most distant pair and adds the target furthest from its nearest selected neighbour until eight are included. Ensembl order resolves ties. Divide the mean measured distance among these 28 pairs by the mean over all eligible pairs. Subtract one from the ratio and multiply by 100 to express a percentage gain.

**Expression accuracy.** Pearson correlation is computed across the 5,647 genes for each target before averaging over targets. Mean squared error uses the original signed changes in log-normalised expression.

**Averaging.** For pair matching and both expression scores, average within each state, then within each study and then across the five studies. Eight-way identification and distance ratios give each of the seven states equal weight.

## Fig. 7 diagnostics

Each row of `coverage_index.csv` flags a target in its evaluation state. Row numbers start at one and follow the target order in the corresponding NPZ file. An earlier measurement exists for 205 of the 242 target–state profiles.

The first five measures in `diagnostic_summary.csv` report eight-way identification accuracy in percent. **All** uses every original decision. **All eight covered** and **Mixed panel** divide the panels according to whether all eight candidates or only some candidates had earlier measurements. **True target covered** and **True target not covered** divide individual responses by whether the gene that produced them had a prior measurement. The latter comparison uses the true identity after scoring. The two groups contain different genes.

For the correlation analysis, each entry in a state-specific matrix is the Pearson correlation between the prediction for the row target and the measurement for the column target. **Pearson** is the mean diagonal entry. **Shared_term** is the mean across the entire matrix, including its diagonal. **Target_term** is their difference. This separates the agreement in the mean response pattern from the contribution of differences among targets.

The summary enumerates all 3,125 ordered samples of five studies drawn with replacement and keeps the states of each study together. Lower and upper limits are the 2.5th and 97.5th percentiles. Differences subtract each method from scPertEcho on the same resample. Accuracy differences are in percentage points. The diagnostic tables describe the fixed predictions and the original candidate sets.

## Additional checks

**Label exchange.** The matched analysis comprises 532 pairs from 129 targets in 25 groups. The observed labels and 4,999 random reassignments are scored using fixed predictions. Each reassignment applies the same label changes across all occurrences of a target and all methods. The summary includes the count of randomized scores meeting or exceeding the observed score. The experiment tests how much target identity is discernible under matched coverage.

**Retaining pairs.** Each predictor ranks pairs within a state by predicted Euclidean distance. Retain the highest 25%, 50%, 75% or 100% with equal fractional weights for ties at the boundary. Average accuracy using the study weights for pair matching. In `Shared_pair_subsets.csv` the first column identifies who chose the pairs and the second identifies who assigned their labels. Compare rows with the same selector and retention fraction to evaluate all predictors on exactly the same pairs.
