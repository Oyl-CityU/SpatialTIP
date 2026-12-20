# SpatialTIP: a multimodal pretrained framework for imputing missing values in spatial transcriptomics

## Table of Contents

- [Overview](#overview)
- [Installation](#installation)
- [Data Preparation](#data-preparation)
- [Model Architecture](#model-architecture)
- [Usage](#usage)
  - [Pretraining](#1-pretraining)
  - [Fine-tuning](#2-fine-tuning)
  - [Gene Imputation](#3-gene-imputation)
  - [Spatial Clustering](#4-spatial-clustering)
- [Project Structure](#project-structure)
- [Evaluation metrics](#evaluation-metrics)
- [Revision experiment code](#revision-experiment-code)

## Overview

SpatialTIP leverages a ViT-L vision encoder (UNI pretrained) cross-attended to a BERT-style gene expression decoder. 

### Key Features

- 🔬 **Gene Imputation**: Predict missing/unexpressed gene values
- 🗺️ **Spatial Clustering**: Identify spatial domains from imputed expression
- 🖼️ **Vision-Gene Integration**: Combines histology images with transcriptomics

## Installation

### Requirements

- Python 3.9
- CUDA 11.8
- R with mclust package (for clustering)

### Setup

```bash
# Create conda environment
conda env create -f environment.yml
conda activate spatialtip

# Check the R installation used by the clustering notebook.
Rscript -e 'library(mclust)'
```

### Download Pretrained Weights

The scFoundation loader imported by `utils.py` is included in `scFoundation/model/`.
Its Python dependencies are listed in `environment.yml`. SpatialTIP does not
require a separate scFoundation checkpoint.

For pretraining from scratch, place the UNI ViT-L weights at
```
uni/checkpoints/pytorch_model.bin
```

Download `SpatialTIP_pretrained_weights.zip` from [Zenodo](https://doi.org/10.5281/zenodo.24190198).
Extract the following files into `spatialtip_model/` using their original filenames.

| File in the archive | Repository vocabulary | Tissue mapping in `hest_data/` |
|---|---|---|
| `healthy/spatialtip_hest_healthy_3k.pt` | `hest_data/vocabulary_healthy_3k.json` | `tissue_dict_healthy.json` |
| `cancer/spatialtip_hest_cancer_3k.pt` | `hest_data/vocabulary_cancer_3k.json` | `tissue_dict_cancer.json` |

Use the repository's `vocabulary_*_3k.json` files. Their gene-to-ID mappings match
those in the weight archive. The healthy checkpoint is the default for
fine-tuning and ordinary inference. For cancer inference, pass
`--checkpoint_path spatialtip_model/spatialtip_hest_cancer_3k.pt` with the cancer
vocabulary and model sizes listed below.
Inference and fine-tuning load the vision encoder from the complete SpatialTIP checkpoint.
Always use the exact gene IDs and tissue IDs associated with the checkpoint.

## Data Preparation

### Data Format

SpatialTIP expects the following data structure:

```
hest_data/
├── st/                          # Raw counts for reference analyses
├── st_healthy_3k/               # Prepared pretraining panels
├── st_healthy_6k_v1/            # Prepared target panels, e.g. MISC1.h5ad
├── patches/                     # Image patches (.h5)
│   ├── MISC1.h5
│   ├── MISC2.h5
│   └── ...
├── vocabulary_healthy_3k.json
├── vocabulary_cancer_3k.json
├── tissue_dict_healthy.json
└── tissue_dict_cancer.json
```

### Data Processing Pipeline

**Step 1: Download HEST Dataset** (Optional)

```bash
python hest_download.py
```

**Step 2. Prepare model inputs**

The training and inference scripts expect processed panels. Use the [processed data archive](https://doi.org/10.5281/zenodo.24190756)
or prepare the panels separately. Put the files in the directories above or pass the
explicit paths shown below for inference. Each H5AD should have a sparse, normalized,
log-transformed expression matrix, spot barcodes in `obs_names`, genes in `var_names`,
and integer organ codes in `obs['tissue']`. Spatial pooling requires `obsm['spatial']`.
Patch H5 files must contain matching `barcode` and `img` arrays.

## Model Architecture

### Components

| Component | File | Description |
|-----------|------|-------------|
| Core BERT | `spatialtip.py` | BERT-style encoder-decoder with cross-attention |
| Model Wrapper | `spatialtip_model.py` | Combines vision encoder with gene decoder |
| Initialization | `spatialtip_init.py` | Model initialization utilities |
| Dataset | `dataset.py` | Data loading utilities |


### Configuration Parameters

**Important:** Model configuration in `spatialtip_init.py` depends on the training dataset. Key parameters that vary:

| Parameter | Description | Varies By |
|-----------|-------------|-----------|
| `vocab_size` | Number of embedding rows, including CLS | Checkpoint vocabulary |
| `tissue_type` | Number of tissue embedding rows | Checkpoint embedding shape |
| `max_seq_len` | Maximum sequence length | Checkpoint configuration |

The healthy defaults are `--vocab_size 20938 --tissue_type 5`. For the archived cancer
checkpoint use `--vocabulary_path hest_data/vocabulary_cancer_3k.json --vocab_size 20408 --tissue_type 8`
with the cancer tissue mapping. The cancer checkpoint has eight embedding rows for
seven named tissue codes. The default sequence capacity is 6,001 including CLS.
The prepared panel determines which genes enter the model.

## Usage

### 1. Pretraining

Skip pretraining to use the Zenodo weights. To train from scratch, `train.py` uses
21 healthy sections and saves the best model as `spatialtip_hest_healthy_3k.pt`
in a separate directory so the downloaded weights stay intact. To evaluate a new
run, pass its file path to `impute.py --checkpoint_path`.

```bash
torchrun --nproc_per_node=4 train.py \
    --batch_size 32 \
    --epochs 80 \
    --learning_rate 1e-4 \
    --mask_prob 0.15 \
    --world_size 4 \
    --save_dir spatialtip_model/retrained
```

**Key Arguments:**
| Argument | Default | Description |
|----------|---------|-------------|
| `--batch_size` | 32 | Batch size per GPU |
| `--epochs` | 80 | Number of training epochs |
| `--learning_rate` | 1e-4 | Learning rate |
| `--mask_prob` | 0.15 | Probability of masking non-zero genes |
| `--world_size` | 4 | Number of GPUs |
| `--save_dir` | spatialtip_model/retrained | Model save directory |

### 2. Fine-tuning

All three modes use `finetune.py` and the complete SpatialTIP checkpoint. The
default checkpoint is `spatialtip_model/spatialtip_hest_healthy_3k.pt`.
Use `--checkpoint_path` to select a different input and `--save_dir` to change
the output directory.

| Mode | Default result directory |
|---|---|
| Standard | `Result/standard/{seed}/{sample}/` |
| Uniform | `Result/uniform/{seed}/{sample}_{ratio}/` |
| [EDM](#edm-preparation-and-recovery) | `Result/edm/{seed}/{sample}_{ratio}/` |

Fine-tuning writes `finetune.pt`, inference writes `prediction.h5ad` and masked
evaluation writes `evaluation_metrics.csv`. Use the same sample, seed and mask
ratio throughout a run. Smoke and pilot runs use their own subdirectories.
Reusing the same settings replaces the corresponding outputs. When comparing
checkpoints, give each run separate output paths.

#### Standard Fine-tuning (`finetune.py`)

Fine-tune on **original unmasked data** for general adaptation to a specific sample:

```bash
torchrun --nproc_per_node=4 finetune.py \
    --sample MISC5 \
    --epochs 60 \
    --train_mask_prob 0.6 \
    --batch_size 32
```

#### Uniform-mask fine-tuning

```bash
torchrun --nproc_per_node=4 finetune.py \
    --sample MISC1 \
    --mask_ratio 0.2 \
    --epochs 60
```

| Mode | Arguments to `finetune.py` | Evaluation holdouts |
|---|---|---|
| Standard | `--sample MISC5` | None |
| Uniform | `--sample MISC1 --mask_ratio 0.2` | Generated from expressed genes after patch alignment |
| [EDM](#edm-preparation-and-recovery) | `--adata_path MASK_FOLDER/input.h5ad --heldout_path MASK_FOLDER/heldout.npz` | Read from the prepared mask |

For Uniform, supply the original panel. The script saves the masked H5AD and
numeric keep mask for inference and evaluation. For EDM, `--heldout_path` selects
the prepared mask even when `--mask_ratio` is supplied. The aliases
`--finetune_sample` and `--test_mask_prob` remain available.

Both masked modes hide evaluation targets during training and validation. Their
input is `-1` and their label is `-2`, excluding them from dynamic masking and
reconstruction loss. Intrinsic zeros remain eligible for dynamic masking.
All modes use a seeded 80/20 split and repeatable validation masks. Validation
retains the final partial batch. The default is a full run
of up to 60 epochs. Use `--run_mode smoke` for a two-step check without saving
weights. Use `--keep_partial_train_batch` on small panels.

Historical Uniform runs could select hidden entries as zero targets. The revised
supervision and validation policy can change the selected checkpoint and metrics.

### 3. Gene Imputation

#### General Imputation (`impute.py`)

Run `impute.py` on observed or pre-masked expression. It masks zero values, keeps the observed nonzero inputs and saves predictions for all genes before assembly and smoothing. A full pretrained or fine-tuned checkpoint supplies the vision weights.

`dataset.py` matches patches by decoded barcode and retains expression row order. It excludes spots without images before ordinary inference and before uniform mask generation. EDM preparation aligns the rows before generating its boolean mask. Regenerate old masks and predictions if the spot set changed.

```bash
python impute.py \
    --sample MISC1 \
    --model_dir spatialtip_model \
    --model_name spatialtip_hest_healthy_3k.pt
```

**Default output** is `Result/standard/{seed}/{sample}/prediction.h5ad`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--sample` | MISC1 | Sample to impute |
| `--model_dir` | spatialtip_model | Model directory |
| `--model_name` | spatialtip_hest_healthy_3k.pt | Model filename |
| `--data_dir` | hest_data | Data directory |
| `--data_subdir` | st_healthy_6k_v1 | Data subdirectory |
| `--patches_dir` | hest_data/patches | Patches directory |
| `--vocabulary_path` | hest_data/vocabulary_healthy_3k.json | Vocabulary file |
| `--output_dir` | Unset | Override directory and use `{sample}_imputed.h5ad` |
| `--device` | cuda:0 | Device to use |
| `--batch_size` | 64 | Batch size |

Explicit `--adata_path`, `--patches_path`, `--checkpoint_path` and `--output_path` override the directory and sample defaults. Use the checkpoint's `--vocabulary_path`, `--vocab_size`, `--tissue_type` and `--max_seq_len`. Add `--resize_images` for HD patches.

#### Uniform-mask imputation

Use `--mask_ratio` to select the prepared uniform-mask files. The ratio selects the input and results directory without generating a new mask. Run `evaluate.py` separately to compare predictions against ground truth.

```bash
python impute.py \
    --sample MISC1 \
    --mask_ratio 0.2
```

**Default output** is `Result/uniform/{seed}/{sample}_{ratio}/prediction.h5ad`.

| Argument | Default | Description |
|----------|---------|-------------|
| `--sample` | MISC2 | Sample to evaluate |
| `--mask_ratio` | 1.0 if only `--masked_data_subdir` is given | Masking probability in file names |
| `--model_dir` | Uniform result directory | Model directory |
| `--model_name` | finetune.pt | Use `--checkpoint_path` for a different checkpoint |
| `--data_dir` | hest_data | Data directory |
| `--masked_data_subdir` | st_healthy_6k_masked_{seed} | Masked data subdirectory |
| `--output_dir` | Unset | Override directory and use `{sample}_{ratio}.h5ad` |
| `--device` | cuda:0 | Device to use |
| `--batch_size` | 32 | Batch size |

| Input | How to select it in `impute.py` |
|-------|-------------------------------|
| Ordinary | Use the standard arguments or explicit input and output files |
| Uniform | Specify `--mask_ratio` or `--masked_data_subdir` |
| EDM | Pass the prepared input and explicit paths in the [EDM example](#edm-preparation-and-recovery) |

All three paths process the full aligned input. For compatibility, `impute.py` also accepts
`--test_sample` for `--sample` and `--test_mask_prob` for `--mask_ratio`.

All three paths save raw model predictions in `adata.X`. Evaluation and clustering
assemble the expression matrix and apply spatial smoothing after inference.
For prepared EDM `input.h5ad`, the default output directory uses the sample, seed and
ratio from the adjacent `config.json`. Explicit flags take precedence. Pass `--seed`
to set the fine-tuning RNG as well (default 2024). For a custom
EDM input without this metadata, pass `--edm --sample MISC1 --seed 42 --mask_ratio 0.4`
to `impute.py` with the actual sample, seed and ratio. Other explicit H5AD paths
follow the standard or Uniform naming rules. `--output_path` always takes precedence.

### 4. Spatial Clustering

After standard fine-tuning on MISC5, generate the input for the default notebook example.

```bash
python impute.py --sample MISC5 --checkpoint_path Result/standard/2024/MISC5/finetune.pt
```

Run [spatial_domain_clustering.ipynb](spatial_domain_clustering.ipynb) from the project root.
For a different sample, set `test_sample` and adjust `n_clusters` in the notebook.

**Key Steps:**
1. Load original and imputed data
2. Combine imputed values with original non-zero values
3. Apply spatial neighbor smoothing
4. Dimensionality reduction with PCA
5. Clustering with mclust (GMM-based)
6. Optional label refinement

**Input Files:**
- Original panel in `hest_data/st_healthy_6k_v1/{sample}.h5ad`
- Imputed panel in `Result/standard/{seed}/{sample}/prediction.h5ad`

**Output:**
- Clustering visualization: `figures/clustering/{sample}/clustering_result.png`
- Clustered adata: `Results/{sample}/spatialtip_clustered.h5ad`

### Evaluation Metrics

Calculate evaluation metrics for imputation results:

```bash
python evaluate.py \
    --sample MISC1 \
    --mask_ratio 0.2
```

Uniform and EDM evaluation each read `prediction.h5ad` and write one row of six
final metrics to `evaluation_metrics.csv` in their respective result directory.
An explicit `--output_dir` keeps the legacy filename
`{sample}_{ratio}_evaluation_metrics.csv` or `recovery_metrics.csv` if the EDM
command omits the sample or ratio. Keep these override directories separate.

Evaluation restores observed nonzeros, fills input zeros with predictions and applies
one round of spatial smoothing by default. Only held-out entries are scored.

**Metrics:**
- RMSE / MAE
- Spot-wise Pearson Correlation Coefficient (PCC)
- Spot-wise Cosine Similarity
- Gene-wise PCC
- Gene-wise Cosine Similarity

| Argument | Default | Description |
|----------|---------|-------------|
| `--sample` | MISC3 | Sample name |
| `--mask_ratio` | 0.2 | Mask probability (alias `--mask_prob`) |
| `--seed` | 2024 | Random seed |
| `--data_dir` | hest_data | Data directory |
| `--masked_data_subdir` | st_healthy_6k_masked_{seed} | Masked data subdirectory |
| `--original_data_subdir` | st_healthy_6k_v1 | Original data subdirectory |
| `--imputed_data_dir` | Unset | Read legacy Uniform files named `{sample}_{ratio}.h5ad` |
| `--masks_dir` | hest_data/masks_healthy_6k_{seed} | Masks directory |
| `--output_dir` | Unset | Override the mode-specific metrics directory |
| `--no_spatial_smoothing` | False | Disable spatial neighbor smoothing |
| `--radius` | 150 | Spatial radius (alias `--rad_cutoff`) |
| `--n_neighbors` | Unset | Number of nearest neighbors excluding self, overrides radius |

## Project Structure

```
SpatialTIP/
├── spatialtip.py              # Core BERT architecture
├── spatialtip_model.py        # Main model class
├── spatialtip_init.py         # Model initialization
├── dataset.py                 # Dataset classes
├── utils.py                   # Utility functions
│
├── train.py                   # Pretraining script
├── finetune.py                # Fine-tuning script
│
├── impute.py                  # Ordinary, uniform-mask and EDM imputation
├── evaluate.py                # Final imputation evaluation
├── recovery_metrics.py        # Shared recovery metrics
├── result_paths.py            # Default output directories
├── spatial_metrics.py         # Spatial domain metrics
├── spatial_smoothing.py       # Assembly and neighbor smoothing
├── spatial_domain_clustering.ipynb  # Spatial clustering tutorial
│
├── experiments/edm/           # EDM preparation and baseline comparisons
├── scFoundation/              # Model loader and definitions
├── scBERT/                    # Gene encoder components
├── hest_download.py           # HEST dataset downloader
│
├── environment.yml            # Conda environment
└── README.md                  # This file
```

## Sample ID Mapping

DLPFC samples map to standard dataset IDs:

| Sample | Dataset ID | Sample | Dataset ID |
|--------|-----------|--------|-----------|
| MISC1 | 151676 | MISC7 | 151670 |
| MISC2 | 151675 | MISC8 | 151669 |
| MISC3 | 151674 | MISC9 | 151510 |
| MISC4 | 151673 | MISC10 | 151509 |
| MISC5 | 151672 | MISC11 | 151508 |
| MISC6 | 151671 | MISC12 | 151507 |

## Dependencies

| Package | Version |
|---------|---------|
| PyTorch | 2.4.0 |
| CUDA | 11.8 |
| flash-attn | 2.6.3 |
| timm | 1.0.9 |
| transformers | 4.44.2 |
| scanpy | 1.10.2 |
| anndata | 0.10.9 |
| rpy2 | 3.5.11 |

## License

This project is licensed under the Apache 2.0 License.


## Archived analysis resources

Processed datasets: https://doi.org/10.5281/zenodo.24190756

Use each SpatialTIP checkpoint with its exact original gene-to-ID vocabulary and tissue mapping. Shared inference accepts both the archived `stGPT.` decoder prefix and the public `spatialtip.` prefix.


## Revision experiment code

All runs share the dataset, model and inference code. Uniform and EDM recovery
use the same evaluator. They generate masks separately and use the same fine-tuning policy.
Run commands from the repository root. GPU training/inference
requires the original CUDA environment and FlashAttention; CPU checks do not validate GPU runs.

### EDM preparation and recovery

`experiments/edm/prepare.py` generates a boolean mask (`True = held-out observed nonzero`),
`input.h5ad`, and its configuration. Intrinsic zeros are never selected. Supply frozen
training-derived gene effects, or fit them using only the exact training panels belonging
to the selected pretrained model. Target expression must not enter that fit.

```bash
python -m experiments.edm.prepare --sample MISC1 \
  --expression hest_data/st_healthy_opus/MISC1.h5ad \
  --patches hest_data/st/patches/MISC1.h5 \
  --training-inputs TRAINING_PANEL_1.h5ad TRAINING_PANEL_2.h5ad \
  --mask_ratio 0.4 --seed 42
```

Replace the two illustrative training paths with the **complete actual training panel list**.
For subsequent targets use `--gene-effects PATH_TO_GENERATED_GENE_EFFECT_JSON` instead.
This release provides the preparation code. Generate masked panels locally from the
pre-mask data. Masking defaults to `experiments/edm/healthy_expression_smoke/expression_gene/42/MISC1_0.4/`;
this historical directory name is retained for the baseline adapters. It does not imply
that the preparation or a run is a smoke test. Other samples/ratios use the matching path.
To reproduce existing results, the source gene/spot axes, normalization and frozen training
effects must match the experimental input version; a different processed panel is a new run.

```bash
torchrun --standalone --nproc_per_node=4 finetune.py \
  --sample MISC1 --seed 42 --mask_ratio 0.4 \
  --adata_path MASK_FOLDER/input.h5ad --heldout_path MASK_FOLDER/heldout.npz \
  --patches_path hest_data/st/patches/MISC1.h5 \
  --checkpoint_path spatialtip_model/spatialtip_hest_healthy_3k.pt
python impute.py --sample MISC1 --batch_size 32 \
  --adata_path MASK_FOLDER/input.h5ad --patches_path hest_data/st/patches/MISC1.h5 \
  --checkpoint_path Result/edm/42/MISC1_0.4/finetune.pt
python evaluate.py --sample MISC1 --seed 42 --mask_ratio 0.4 \
  --adata_path MASK_FOLDER/input.h5ad --truth_path hest_data/st_healthy_opus/MISC1.h5ad \
  --heldout_path MASK_FOLDER/heldout.npz
```

Replace uppercase paths with actual files. The EDM `--heldout_path` points to
`heldout.npz`, a spot-by-gene boolean matrix aligned to the prepared input.
`True` marks an originally positive entry hidden for evaluation. During EDM
fine-tuning and validation, its input is the mask token (`-1`) and its label
is `-2`, which excludes it from reconstruction loss. Inference only needs the
prepared expression matrix and the usual model and image inputs. Uniform files
use the opposite convention (`0` marks a held-out entry). The dataset converts
this keep mask to the same boolean holdout representation used for EDM.

For EDM inference, the prepared `input.h5ad` already contains the mask. Omit `--mask_ratio`
in `impute.py` and pass it to preparation and evaluation. Preparation also accepts `--ratio`.
Pass the actual model's
`--vocab_size`, `--tissue_type` and `--max_seq_len` where they differ from healthy defaults.
For NoFT, skip fine-tuning and use `--checkpoint_path spatialtip_model/spatialtip_hest_healthy_3k.pt`
in the inference command. To keep both predictions, set `--output_path` to
`Result/edm/42/MISC1_0.4/noft/prediction.h5ad`. Pass that file as `--prediction_path`
and its parent as `--output_dir` when evaluating NoFT.
The historical healthy EDM runs used different pretrained
parameters, so results with the Zenodo checkpoint may differ.

### Cross-tissue inputs

Use the same EDM commands. For HD patches add `--resize_images` to both
fine-tuning and inference. For an unknown organ set `obs['tissue']` to `-1`.
The shared `TissueEncoder` returns a zero vector for these spots and uses the
checkpoint embeddings for known tissue IDs.

### Baseline comparisons

The adapters below retain their experimental algorithm calls and settings. Install each
method in its own compatible environment. For source-based dependencies, place the
original method code in `../baselines/{GraphST,STAGATE,SEDR,MIST,stlearn}`. These third-party
sources, model weights and environments are not bundled here.

```bash
python -m experiments.edm.run_magic --samples MISC1 --ratio 0.4
python -m experiments.edm.run_uploaded_graph_baselines --methods GraphST --samples MISC1 --ratio 0.4
python -m experiments.edm.run_mist --samples MISC1 --ratio 0.4
python -m experiments.edm.run_stlearn --samples MISC1 --ratio 0.4
python -m experiments.edm.evaluate_uploaded_reference_predictions \
  --method BLEEP --samples MISC1 --ratio 0.4 \
  --prediction-dir BASELINE_PREDICTIONS --output-dir BASELINE_METRICS
```

GraphST/STAGATE/SEDR use the corresponding `--methods` value. BLEEP and OmiCLIP retained
reference-generated predictions are evaluated through the last command; their training
is not replaced by a new implementation. Baseline adapters expect normalized truth at
`hest_data/st_healthy_opus/<sample>.h5ad`, patches at `hest_data/st/patches/<sample>.h5`,
and the frozen masks at the preparation paths above. Baseline predictions must be from
the intended experimental protocol, with matching gene/barcode identities.

ALRA/scImpute/ZINB-WaVE reference adapters are provided in `run_reference_pilot.R`.
Use `python -m experiments.edm.export_reference_inputs --sample MISC1 --output REF_INPUT`,
then `Rscript experiments/edm/run_reference_pilot.R . REF_INPUT REF_OUTPUT ALRA formal`
(or `scImpute`/`ZINB_WaVE`). These reference/proxy adapters require matching raw integer
counts at `hest_data/st/<sample>.h5ad`; normalized expression is not a substitute.
They are separate from the EDM recovery baseline table.

### Original-zero proxy analysis

```bash
python -m experiments.edm.evaluate_cross_section_zero_proxy
python -m experiments.edm.evaluate_layer_marker_distortion
python -m experiments.edm.evaluate_baseline_false_positive --methods SpatialTIP
```

The five target sections, same-patient reference sections, label rules and numerical
scoring follow the actual revision analysis. These are operational proxy labels, not
molecular ground truth. DLPFC annotations are assembled from the original repository's
`DLPFC/*/*_truth.txt`. The analysis additionally requires the reference sections' raw
counts with coverage of target genes, the matching normalized target panels, EDM masks,
and saved predictions. The processed-data archive alone does not supply all these inputs.

Historical prediction locations are retained. Optionally set `SPATIALTIP_PREDICTION_MANIFEST`
to a JSON file mapping method then sample to the prediction file, for example
`{"SpatialTIP": {"MISC1": "/path/MISC1/prediction.h5ad"}}`, with all five samples present.
SpatialTIP files must be named `prediction.h5ad` for the label-building scripts.
Use the final evaluator's `--methods` to select available methods; each comparison uses
its common gene universe. Outputs from a different method set are not automatically
identical to a previously reported comparison.

### Spatial-domain metrics

Section 8 of `spatial_domain_clustering.ipynb` now also calls `spatial_metrics.py` for NMI,
boundary-edge F1, boundary accuracy and spatial continuity. The notebook aligns the
observed panel to the prediction axes. Edges use a radius of 1.25 times the median nearest-neighbor distance;
boundary metrics use edges with annotated endpoints. Continuity uses all spatial edges.

Reference adapter package versions used in the research environment were ALRA 0.0.0.9000, scImpute 0.0.9 and ZINB-WaVE 1.24.0. The graph/SME baseline adapters require their original method dependencies; they are not part of the base SpatialTIP environment.


### Shared spatial smoothing

All SpatialTIP output-smoothing entries use `spatial_smoothing.py`. Observed nonzero
input values are retained and predictions fill input zeros before pooling. A single
average is computed from that fixed assembled matrix over self and the undirected
neighbor graph. DLPFC uses radius 150. Other platforms can set `--n_neighbors` in
`evaluate.py` to the experiment's 6--12 neighbors, excluding self.
KNN edges are symmetrized, so the final undirected neighborhood can exceed k.
This replaces sequential in-place updates in the original evaluation/notebook;
historical numerical results have not been recomputed. Original-zero marker metrics
still restore original observed nonzeros after smoothing solely for that endpoint,
as required to isolate effects at originally zero entries. Proxy-label construction
and baseline methods' own spatial operations are unchanged.
