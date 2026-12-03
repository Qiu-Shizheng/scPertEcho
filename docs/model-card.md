# Model card

scPertEcho estimates population-average responses to human genetic perturbations. It was trained on 23,011 target–background profiles from 20 cellular backgrounds using seed 42. Its 1,298,528 trainable parameters form a target-gene encoder, untreated-state encoder, state gate, target–state fusion, output-gene representation and separate RNA and differential-expression heads. The two numerical assets in release 1.0.0 contain learned weights, fitted transformation coefficients and gene identifiers. The files load as NumPy arrays without pickle.

## Interpretation

Each output row represents one target gene in one cell population. Each column represents a downstream gene.

| Output | Interpretation |
| --- | --- |
| `rna_residual` | Network estimate of the expression change relative to a typical perturbation response, in standardised units. |
| `de_logit_residual` | Network adjustment to the prior log odds that a gene is differentially expressed. |
| `response` | Predicted difference in mean expression between perturbed and control cells, on the supplied calibration scale. Positive values indicate increased expression. |
| `de_score` | Estimated probability of differential expression under the supplied assay calibration. Its interpretation depends on how differential expression was called in the reference data. |

Supply calibration to obtain `response` and `de_score`. A previous measurement of the same perturbation can refine both. Use signed expression changes on the same scale as the observed responses for profile matching. [Calibration and measurement formats](input-format.md)

## Identifying perturbations across cell states

Two known genes are perturbed separately in cells of the same type. With the gene labels hidden, the task is to match each gene to the cell group where it was perturbed. Choosing between the two assignments at random gives 50% accuracy. In human developmental cells, scPertEcho reached 65.5% mean identification accuracy and the closest competing predictor reached 65.2% when both received the same adjustment from earlier measurements. Across the broader five-study evaluation, scPertEcho reached 63.1%. Agreement with the ordering of individual transcript changes was weaker.

### Comparisons with measured responses

Consider an experiment in K562 chronic myeloid leukaemia cells. The source of the comparison profile determines which question a match answers.

| Profiles matched to the experimental observations | Question |
| --- | --- |
| Forecasts for each target in the K562 cells under study | Can the predictor distinguish the two perturbations in this population? |
| Responses measured in two random halves of the same experiment | How well does the expression pattern repeat when the sampled cells change? |
| Responses to the same targets measured in an independent K562 experiment | Which differences between the two perturbations persist across experiments in the same cell line? |
| Earlier responses to each target, averaged with weights based on similarity between control cells | How informative are the existing measurements when transferred directly? |

The matching calculation is the same in each case. The random-split comparison uses cell groups drawn from a common experiment, so its accuracy describes within-experiment repeatability.

For a new experiment, supply your own calibration tables and any compatible earlier measurements. The chosen experiments determine which target-specific evidence is available.

## Verification

An installable wheel was tested against frozen numerical outputs from an external K562 chronic myeloid leukaemia screen. For three perturbations across 513 genes, the test encoded actual untreated expression, loaded all 25 parameter tensors, applied eight same-target reference profiles and compared both calibrated output heads to the archived predictions. Maximum absolute differences were below 6 × 10⁻⁸ for the signed responses and 5 × 10⁻⁸ for the DE scores on this panel. This is an implementation agreement check. The public example uses invented records and controls.

The application-level examples and their expected numerical outputs are in [the validation record](validation.json). Small platform-dependent differences can occur in floating-point matrix products.

## Data and attribution

Training data included genome-scale screens in chronic myeloid leukaemia, retinal pigment epithelial and liver tumour cells, signalling-gene perturbations in cancer cell lines, colorectal cancer and kidney-derived cells from X-Atlas/Orion, H1 human embryonic stem cells and primary CD4 T cells. The public encoder reads pinned gene-description embeddings from Arc's PIE sources. Their dataset card identifies the original NCBI Gene descriptions and the embedding model. Users obtain the two gene-text files directly from the originating repository and use them under the original providers' terms. The public release contains the model's fitted principal-component transform and normalisation parameters. Expression matrices, individual cell records and third-party embedding arrays remain available through the original providers.

- [Replogle genome-scale Perturb-seq](https://doi.org/10.1016/j.cell.2022.05.013) and [Nadig et al.](https://doi.org/10.1038/s41588-025-02169-3)
- [Jiang signalling screens](https://doi.org/10.1038/s41556-025-01622-z)
- [Xaira Therapeutics X-Atlas/Orion dataset and terms](https://huggingface.co/datasets/Xaira-Therapeutics/X-Atlas-Orion)
- [Arc Institute Virtual Cell Challenge H1 data](https://github.com/ArcInstitute/arc-virtual-cell-atlas/tree/main/virtual-cell-challenge)
- [Zhu primary T-cell screens, GEO GSE314342](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE314342)
- [PIE gene descriptions and source provenance at the pinned revision](https://huggingface.co/datasets/arcinstitute/PIE_sources/tree/fb624a5158a7f37dfa13a015cdacadb985549d26/gene_text)
- [Ensembl stable gene identifiers and data terms](https://www.ensembl.org/info/about/legal/disclaimer.html)

Use the [repository](https://github.com/Qiu-Shizheng/scPertEcho) to contact the maintainers about redistribution or commercial licensing of the toolkit and fitted weights.
