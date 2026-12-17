# Predicting response profiles with scPertEcho

The [network](../src/scpertecho/network.py) takes a set of candidate targets in one query cell population and returns the predicted change in mean expression of each requested downstream gene. The input to this interface consists of encoded tensors. To use the fitted model with new data, request its weights and aligned feature inputs from the corresponding authors of the paper. These include the source bank, gene order, context order, feature transforms and query descriptors. The public package includes the network implementation and aggregate benchmark statistics. The benchmark statistics support scoring independently of the fitted model.

Install the optional dependency from the repository root.

```sh
python -m pip install '.[inference]'
```

## A runnable example

The following example uses random weights and invented numbers to illustrate the interface. The first query has two earlier measurements and the second has none. The numerical values have no biological interpretation.

```python
import torch
from scpertecho.network import ScPertEcho

torch.manual_seed(42)
g = 15
model = ScPertEcho(n_genes=g).eval()
bank = model.encode_sources(
    gsem=torch.randn(g, 128),
    gene_prior=torch.zeros(g, 134),
    context_ids=torch.tensor([0, 1]),
    effects=torch.randn(2, g),
    labels=torch.zeros(2, g),
    mean=torch.zeros(2, g),
    sd=torch.ones(2, g),
    basal=torch.zeros(2, g),
    scales=torch.zeros(2, 6),
    de_available=torch.tensor([False, False]),
    columns=[torch.arange(g), torch.arange(g)],
)

query = {
    "target": torch.randn(2, 128),
    "prior": torch.zeros(2, 134),
    "basal": torch.tensor([[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]]),
    "context": torch.cat((torch.randn(3, 512), torch.tensor([[1.0, 0.0]] * 3)), dim=1),
    "control_features": torch.zeros(g, 2),
    "sources": torch.tensor([[0, 1], [-1, -1]]),
    "distance": torch.zeros(2),
    "ranks": torch.zeros(2),
    "prior_logit": torch.zeros(g),
    "prior_sd": torch.ones(g),
    "baseline": torch.zeros(g),
}

genes = torch.tensor([9, 2, 4])
prediction = model.predict(bank, genes, query)
print(prediction.shape)  # torch.Size([2, 3])
print(prediction)
prior = model.predict(bank, genes, query, retrieve=False)
torch.testing.assert_close(prediction[1], prior[1])
```

The output has one row per query and follows the requested gene order. The second target uses the same prior prediction whether retrieval is on or off. For a target with earlier measurements, retrieval uses the available entries for each gene.

## Working with fitted parameters

Instantiate `ScPertEcho(n_genes=G)` using the size of the complete fitted gene axis. Load the fitted parameter dictionary with `model.load_state_dict(state_dict, strict=True)`, then call `model.eval()`. Prepare the bank after loading the weights. The bank contains summaries computed with those weights and must be rebuilt if the weights change.

Use one device for the model and all tensors. Supply finite floating-point values in `torch.float32`, integer indices in `torch.long` and availability flags in `torch.bool`. All indices start at zero. Match the fitted gene and context order throughout. The model uses learned gene identifiers and a context indicator for the genome-wide K562 screen at index 20. The study used 31,022 genes on the full axis, 29,640 source profiles and 21 source contexts. The 5,647 common genes used for scoring form a subset of that axis.

### Source bank

Pass the following keyword arguments to `model.encode_sources`. Let G denote genes, R source profiles and C source contexts.

| Argument | Shape | Definition |
| --- | --- | --- |
| `gsem` | G × 128 | Encoded gene descriptions |
| `gene_prior` | G × 134 | Genetic dependency and protein interaction features, with availability flags |
| `context_ids` | R | Context index for each source profile |
| `effects` | R × G | Expression changes from controls. Fill unavailable effects with zero. |
| `labels` | R × G | Negative for an unavailable entry, zero for an observed effect without a positive differential expression call and positive for an observed positive call |
| `mean`, `sd` | C × G each | Gene-specific means and positive standard deviations of source effects |
| `basal` | C × G | Encoded control expression for each source, using half the natural logarithm of one plus five times control expression |
| `scales` | R × 6 | Source response and differential expression ranks, transformed signal size, transformed differential expression frequency, target control expression and its availability |
| `de_available` | C | Indicator of whether a source supplies differential expression calls |
| `columns` | C lists | A vector of distinct measured gene indices for each context |

Source profiles are averaged responses. A pair of source and query records must describe the same perturbed gene on a compatible measurement scale. The caller supplies this alignment in the query. Gene and target priors use 68 dependency features, one dependency flag, 64 interaction features and one interaction flag, in that order.

### Query

Call `model.predict(bank, genes, query)` with a one-dimensional vector of distinct downstream gene indices. Let T be the number of query targets in one population and K the number of source slots, with a minimum of one. The query is a dictionary.

| Key | Shape | Definition |
| --- | --- | --- |
| `target` | T × 128 | Encoded descriptions of the target genes |
| `prior` | T × 134 | Target gene priors, with the same ordering as `gene_prior` |
| `basal` | T × 3 | Transformed target control expression, its availability and the root mean square of the target description capped at three |
| `context` | (C + 1) × 514 | Each row contains 512 standardised control features followed by two indicators for cell-mean and pooled assays. Append the query after all source rows. |
| `control_features` | G × 2 | Transformed query control expression and its availability for each gene |
| `sources` | T × K | Indices of eligible rows in the source bank. Pad unused slots with −1. |
| `distance` | C | Mean squared distances between control features of the query and each source |
| `ranks` | C | Source similarity scores computed from ranks of shared control expression values |
| `prior_logit` | G | Prior log odds of differential expression |
| `prior_sd`, `baseline` | G each | Positive scale and mean change used to express the output in query units |

The model predicts one matrix of shape T × number of requested genes. Use `retrieve=False` to evaluate the functional prior alone. Pass the same full bank to each call when requesting subsets of the gene axis.
