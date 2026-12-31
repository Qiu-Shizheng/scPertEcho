# Prepared panel format

The inference interface starts from NumPy feature arrays. A new dataset needs the same control normalization, target annotations, gene vocabulary and source selection as the training collection. Raw counts alone do not provide these inputs.

For an example, run this command from the repository root.

```sh
scpertecho predict --panel src/scpertecho/inputs/jurkat.npz \
  --features src/scpertecho/inputs/features.npz --output jurkat_responses.npz
```

In Python, use `predict(load_model(), panel_path, features_path)`. The bundled gene dictionary is the default. Only load arrays from a trusted source. The reader requires non-object NumPy arrays.

The panel has one destination context and uses the following axes.

- **T** is the number of candidate targets, **G** the number of readout genes and **R** the number of source records.
- **C** is the number of training contexts, fixed at 21 in training order. Context 20 indexes the genome-wide screen.
- **K** is the maximum number of compatible source records per candidate, with a minimum width of one.

| Array | Shape | Meaning |
| --- | --- | --- |
| target_ids, target_names | T | Target identifiers and symbols |
| gene_ids, gene_names | G | Embedding indices and biological gene identifiers |
| q_target, q_prior | T × 128, T × 134 | Semantic features and functional features with availability indicators |
| q_basal | T × 3 | Target control expression, availability and semantic feature size |
| q_sources | T × K | Zero-based source record indices with −1 padding |
| q_context | (C + 1) × 514 | Anchor gene and assay features, destination in the final row |
| q_ranks, q_distance | C | Control rank similarity logits and control distance |
| q_control_features | G × 2 | Destination control expression feature and availability |
| q_baseline, q_prior_sd, q_prior_logit | G | Training reference mean, scale and differential expression logit |
| b_context_ids | R | Context index of each source record |
| b_effects, b_labels | R × G | Training response and evidence code, with −1 indicating a missing readout |
| b_rec_code, b_rec_rms | R × 96, R | Source summary and root mean square on the original readout axis |
| b_scales | R × 6 | Source evidence and target control features |
| b_mean, b_sd, b_basal | C × G | Source mean, standard deviation and control expression feature |
| b_de_available | C | Availability of differential expression evidence |

Use sorted, unique `gene_ids` in the feature dictionary, aligned to `gsem` and `gene_prior` with widths 128 and 134. All panels must use the same vocabulary ordering as the model. The example arrays provide the required data types. For a query without a source, preserve at least one valid reference row in the bank and use −1 throughout the corresponding row of `q_sources`.

The two identifier arrays `gene_ids` and `gene_names` distinguish the model's integer embedding indices from public Ensembl gene identifiers. Align all measurements using the latter. The supplied panels use 64-bit integer indices, 32-bit floating point features, signed 8-bit evidence codes, Boolean evidence availability and Unicode strings for public identifiers.

For a smaller query from a prepared panel, subset the target arrays together and retain the original source bank and gene order.

```python
import numpy as np
from scpertecho import load_model, predict

fields = {"target_ids", "target_names", "q_sources", "q_prior", "q_target", "q_basal"}
with np.load("src/scpertecho/inputs/iPSC.npz", allow_pickle=False) as data:
    subset = {key: data[key][:2] if key in fields else data[key] for key in data}
with open("two_targets.npz", "xb") as stream:
    np.savez_compressed(stream, **subset)
out = predict(load_model(), "two_targets.npz")
print(out["response"].shape)  # (2, 5647)
```
