# Original implementation and revision additions

## Shared dataset, model, inference and evaluation

`dataset.py` now matches decoded patch barcodes and supports optional held-out labels
and image resizing. Uniform masks are generated after alignment. All inference paths
now use `impute.py` and mask zeros. Use `--mask_ratio` for uniform-mask paths
or pass the prepared EDM input with `--adata_path`. Inference processes the
full aligned input. These changes can affect ordinary inference and the spot
set. Historical results have not been recomputed.

The shared tissue encoder uses a zero vector for unknown organs (`-1`).
The clustering notebook reads the ordinary inference output directly.
The default healthy vocabulary is `hest_data/vocabulary_healthy_3k.json`.
Fine-tuning and ordinary inference default to the Zenodo healthy
checkpoint. New pretraining runs write the same filename under `spatialtip_model/retrained/`.
Recovery evaluation and baseline adapters share `recovery_metrics.py`.

Default result paths now separate standard, uniform and EDM runs by seed and
sample, with the mask ratio included for masked runs. `finetune.py`
writes `finetune.pt` and uses `--checkpoint_path` for pretrained input.
Use explicit paths for older checkpoints and predictions. Existing files
have not been moved.

Standard, Uniform and EDM now share the EDM training loop in `finetune.py`.
Supply `--mask_ratio` for Uniform or `--adata_path` and `--heldout_path` for EDM.
The saved mask formats are unchanged. Both masked modes now exclude evaluation
holdouts from dynamic masking and reconstruction targets, retaining the original
loss reduction. Validation resets its random seed and keeps the final partial batch.
DDP handles gradient averaging. The model loads the full checkpoint strictly.
The default run is now formal for all inputs, with up to 60 epochs (formerly
30 by default for Uniform). Request smoke mode explicitly for a short check.
The updated policy can change historical standard and Uniform results.
The shared `evaluate.py` reads both mask formats and writes only the six final
recovery metrics in one CSV row.

## Earlier release notes

Updated 2026-11-14. Baseline: https://github.com/Yoyiming/SpatialTIP/tree/d2d076f0f2aa5195df926bbf916b83976a22d529

All 46 original public files remain. The four original fine-tuning/inference scripts
retain only the previously added checkpoint prefix compatibility. The original
training, input masking, model, evaluation and clustering computation is unchanged.
The clustering notebook's evaluation cell additionally calls spatial_metrics.py;
all other notebook cells are unchanged. README includes archive and revision usage.

The authorized revision additions comprise independent EDM preparation, actual EDM
fine-tuning/inference and recovery evaluation dependencies; MAGIC, MIST, stLearn,
GraphST/STAGATE/SEDR adapters and existing-prediction evaluation; reference-method
adapters; original-zero proxy/marker evaluation; unknown-organ tissue handling and
optional HD image resizing. No dedicated ablation, raw-control, sensitivity or
gene-sparsity experiment runners are included.

The EDM scientific implementations were taken from the actual research scripts.
Release adaptations expose the
preparation source paths and training-only gene-effect inputs, use project-relative
baseline paths, remove the ablation CLI, provide annotation assembly from original
DLPFC labels and optional prediction-path manifests. The proxy driver retains the
reported raw-score comparisons and omits exploratory threshold-calibration branches.
The original-zero analysis still requires matching raw reference counts.

Validation: all Python and notebook code parses; nine EDM seed/ratio combinations
match the original dependent_mask function exactly; a real H5AD masking roundtrip
passes; recovery/spatial metric fixtures pass; shared EDM utility definitions are
AST-identical to the original utility functions. Only the notebook evaluation cell
changed. Full CUDA training, third-party baseline execution, real checkpoint loading
and historical result reproduction have not been rerun. The documented historical
corrected healthy checkpoint is not silently replaced with the archived original one.

This update contains the author-selected revision experiment code and spatial-smoothing alignment.

The 2026-12-20 update includes the scFoundation loader imported by `utils.py`,
its model definitions and its gene index. The original SpatialTIP import and
training and inference code are unchanged.

Author-authorized spatial-smoothing alignment: all SpatialTIP output paths now share spatial_smoothing.py. The original evaluator and notebook now pool synchronously from the fixed completed matrix; the notebook assembly now preserves observed nonzeros and fills zeros. Radius/KNN graph is undirected and includes self. This supersedes the unchanged-evaluation statements above for these specific steps. Historical metrics were not rerun.
