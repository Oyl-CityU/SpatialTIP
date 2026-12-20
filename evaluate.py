import scanpy as sc
import os
import argparse
import numpy as np
import pandas as pd
import scipy as sp
from pathlib import Path
from result_paths import edm_config, result_dir
from recovery_metrics import recovery_metrics
from spatial_smoothing import complete_expression, spatial_neighbors, average_pool


parser = argparse.ArgumentParser(description='Evaluate imputation metrics')
parser.add_argument('--sample', help='sample name (Uniform default: MISC3)')
parser.add_argument('--mask_ratio', '--mask_prob', dest='mask_prob', type=float, help='mask probability (Uniform default: 0.2)')
parser.add_argument('--seed', type=int, help='seed (default: prepared EDM seed or 2024)')

# Data paths
parser.add_argument('--data_dir', type=str, default='hest_data', help='data directory')
parser.add_argument('--masked_data_subdir', type=str, default=None, help='masked data subdirectory (default: st_healthy_6k_masked_{seed})')
parser.add_argument('--original_data_subdir', type=str, default='st_healthy_6k_v1', help='original data subdirectory')
parser.add_argument('--imputed_data_dir', help='directory of legacy Uniform predictions named {sample}_{ratio}.h5ad')
parser.add_argument('--masks_dir', type=str, default=None, help='masks directory (default: hest_data/masks_healthy_6k_{seed})')

# EDM uses explicit files and a boolean holdout mask.
parser.add_argument('--adata_path', help='Masked input H5AD')
parser.add_argument('--truth_path', help='Original expression H5AD')
parser.add_argument('--prediction_path', help='Predicted expression H5AD')
parser.add_argument('--heldout_path', help='Boolean NPZ with True for held-out entries')

# Output paths
parser.add_argument('--output_dir', help='override the mode-specific evaluation directory')

# Spatial smoothing
parser.add_argument('--no_spatial_smoothing', action='store_true', help='disable spatial neighbor smoothing')
parser.add_argument('--rad_cutoff', '--radius', type=float, default=150, help='radius cutoff for spatial network')
parser.add_argument('--n_neighbors', type=int, default=None, help='KNN excluding self; overrides radius')


def evaluate_metrics(true_exp_matrix, imputed_exp_matrix, heldout, save_path):
    """Write the six standard metrics for one final expression matrix."""
    scores = recovery_metrics(true_exp_matrix, imputed_exp_matrix, heldout)
    evaluation_results = pd.DataFrame([{
        'RMSE': scores['RMSE'],
        'MAE': scores['MAE'],
        'Spot-wise PCC': scores['spot_PCC'],
        'Spot-wise Cosine Similarity': scores['spot_CSS'],
        'Gene-wise PCC': scores['gene_PCC'],
        'Gene-wise Cosine Similarity': scores['gene_CSS'],
    }])
    evaluation_results.to_csv(save_path, index=False)
    return evaluation_results


def apply_spatial_smoothing(imputed_matrix, adata, rad_cutoff=150, n_neighbors=None):
    """One-pass average of self and undirected spatial neighbors."""
    return average_pool(imputed_matrix, spatial_neighbors(adata.obsm['spatial'], rad_cutoff, n_neighbors))


def main():
    args = parser.parse_args()
    paths = (args.adata_path, args.truth_path, args.prediction_path, args.heldout_path)
    if any(paths):
        if not all((args.adata_path, args.truth_path, args.heldout_path)):
            parser.error('EDM requires --adata_path, --truth_path and --heldout_path')
        masked_adata_path, original_adata_path, imputed_adata_path, mask_path = paths
        output_dir = args.output_dir
        if not imputed_adata_path or not output_dir:
            config = edm_config(masked_adata_path)
            sample = args.sample or config.get('sample')
            ratio = args.mask_prob if args.mask_prob is not None else config.get('ratio')
            seed = args.seed if args.seed is not None else config.get('seed', 2024)
            if not sample or ratio is None:
                parser.error('EDM default paths require --sample and --mask_ratio or a prepared config.json')
            directory = result_dir('edm', sample, seed, ratio)
            imputed_adata_path = imputed_adata_path or os.path.join(directory, 'prediction.h5ad')
            output_dir = output_dir or directory
        if not Path(masked_adata_path).exists():
            from experiments.edm.prepare import materialize
            materialize(Path(masked_adata_path).parent, masked_adata_path)
    else:
        args.sample = args.sample or 'MISC3'
        if args.seed is None:
            args.seed = 2024
        if args.mask_prob is None:
            args.mask_prob = 0.2
        masked_subdir = args.masked_data_subdir or f'st_healthy_6k_masked_{args.seed}'
        directory = result_dir('uniform', args.sample, args.seed, args.mask_prob)
        masks_dir = args.masks_dir or f'hest_data/masks_healthy_6k_{args.seed}'
        output_dir = args.output_dir or directory
        masked_adata_path = os.path.join(args.data_dir, masked_subdir, f'{args.sample}_{args.mask_prob}.h5ad')
        original_adata_path = os.path.join(args.data_dir, args.original_data_subdir, f'{args.sample}.h5ad')
        imputed_adata_path = os.path.join(directory, 'prediction.h5ad')
        if args.imputed_data_dir:
            imputed_adata_path = os.path.join(args.imputed_data_dir, f'{args.sample}_{args.mask_prob}.h5ad')
        mask_path = os.path.join(masks_dir, f'{args.sample}_{args.mask_prob}_mask.npz')

    print(f'Masked data: {masked_adata_path}')
    print(f'Original data: {original_adata_path}')
    print(f'Imputed data: {imputed_adata_path}')
    print(f'Mask file: {mask_path}')

    adata_masked = sc.read_h5ad(masked_adata_path)
    adata_raw = sc.read_h5ad(original_adata_path)
    adata_imputed = sc.read_h5ad(imputed_adata_path)
    if not adata_imputed.obs_names.equals(adata_masked.obs_names) or not adata_imputed.var_names.equals(adata_masked.var_names):
        raise ValueError('Prediction axes differ from masked data. Align patches before generating the mask.')
    adata_raw = adata_raw[adata_masked.obs_names, adata_masked.var_names]

    mask = sp.sparse.load_npz(mask_path).toarray()
    if mask.shape != adata_masked.shape:
        raise ValueError('Mask shape differs from the aligned expression matrix')
    if args.heldout_path:
        if mask.dtype != bool:
            raise ValueError('EDM requires a boolean mask with True for held-out entries')
        heldout = mask
    else:
        if mask.dtype == bool or not np.all((mask == 0) | (mask == 1)):
            raise ValueError('Uniform requires a numeric keep mask with 0 for held-out entries')
        heldout = mask == 0

    masked_matrix = adata_masked.X.toarray() if sp.sparse.issparse(adata_masked.X) else adata_masked.X
    raw_matrix = adata_raw.X.toarray() if sp.sparse.issparse(adata_raw.X) else adata_raw.X
    prediction = adata_imputed.X.toarray() if sp.sparse.issparse(adata_imputed.X) else adata_imputed.X
    if not np.isfinite(prediction).all():
        raise ValueError('Nonfinite model output')
    if (masked_matrix[heldout] != 0).any():
        raise ValueError('Held-out entries must be hidden in the input')

    imputed_matrix = complete_expression(masked_matrix, prediction)
    # Apply spatial smoothing (enabled by default)
    if not args.no_spatial_smoothing:
        print('Applying spatial smoothing...')
        imputed_matrix = apply_spatial_smoothing(imputed_matrix, adata_masked, args.rad_cutoff, args.n_neighbors)

    # Evaluate metrics
    os.makedirs(output_dir, exist_ok=True)
    filename = 'evaluation_metrics.csv'
    if args.output_dir:
        filename = 'recovery_metrics.csv'
        if args.sample and args.mask_prob is not None:
            filename = f'{args.sample}_{args.mask_prob}_evaluation_metrics.csv'
    output_path = os.path.join(output_dir, filename)

    results = evaluate_metrics(raw_matrix, imputed_matrix, heldout, output_path)
    print(f'\nEvaluation results saved to: {output_path}')
    print(results.to_string(index=False))


if __name__ == '__main__':
    main()
