# Third-party notices

The SpatialTIP source release retains the Apache License 2.0 in [LICENSE](LICENSE). The following adapted components retain their upstream attribution. External model weights are not included in this source release.

## Hugging Face Transformers: BERT implementation

The BERT classes used by SpatialTIP are adapted from the Hugging Face Transformers BERT implementation, with SpatialTIP-specific gene/expression embeddings, multimodal cross-attention, and prediction behavior.

- Upstream source: [Transformers v4.44.2, modeling_bert.py](https://github.com/huggingface/transformers/blob/v4.44.2/src/transformers/models/bert/modeling_bert.py).
- License: Apache License 2.0; see [upstream LICENSE](https://github.com/huggingface/transformers/blob/v4.44.2/LICENSE) and this release's [LICENSE](LICENSE).
- Upstream copyright notices:

  ```text
  Copyright 2018 The Google AI Language Team Authors and The HuggingFace Inc. team.
  Copyright (c) 2018, NVIDIA CORPORATION. All rights reserved.
  ```

The upstream reference identifies the implementation family and license; it does not assert that the original SpatialTIP adaptation was copied from this exact Transformers release.

## scFoundation embedding and model loader

SpatialTIP's `AutoDiscretizationEmbedding2` adapts the continuous-expression embedding in scFoundation's `model/pretrainmodels/mae_autobin.py`. SpatialTIP adds its own defaults and normalization.

The `scFoundation/model` directory includes the loader imported by `utils.py`, its required model definitions, and the gene index from the research code. The loader imports pandas and resolves the gene index relative to its own file. The headers in `performer.py` and `reversible.py` credit [scBERT](https://github.com/TencentAILabHealthcare/scBERT). See also [scBERT's license](scBERT/LICENSE).

- Upstream source: [scFoundation, commit 397631c495eddf9ad6644fc00c6ea8139e651245](https://github.com/biomap-research/scFoundation/blob/397631c495eddf9ad6644fc00c6ea8139e651245/model/pretrainmodels/mae_autobin.py).
- License: Apache License 2.0; see [upstream LICENSE](https://github.com/biomap-research/scFoundation/blob/397631c495eddf9ad6644fc00c6ea8139e651245/LICENSE) and this release's [LICENSE](LICENSE).
- Upstream copyright notice:

  ```text
  Copyright 2023 BioMap (Beijing) Intelligence Technology Limited
  ```

The [scFoundation project](https://github.com/biomap-research/scFoundation) documents separate terms for its model weights. This repository includes no scFoundation weights.

## External dependencies and vision weights

PyTorch, Transformers, timm, and other packages are installed as dependencies rather than vendored as source in this release. Their licenses remain those of their respective projects. UNI vision weights must be obtained separately from [MahmoodLab/UNI](https://huggingface.co/MahmoodLab/UNI), subject to their own access and use terms; this repository's Apache license does not grant rights to those weights.

## scBERT

The repository includes [scBERT](scBERT/) source code and its [GPLv3 license](scBERT/LICENSE).
Training and fine-tuning import `CosineAnnealingWarmupRestarts` from `scBERT/utils.py`.
The release excludes scBERT model weights.
