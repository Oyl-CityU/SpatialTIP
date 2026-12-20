import torch
from torch.utils.data import DataLoader
from spatialtip_model import SpatialTIPModel
import argparse
import os
from pathlib import Path
from result_paths import edm_config, result_dir
from dataset import SpatialTIPData
from utils import tokenize_batch
import tqdm
import numpy as np
import random


parser = argparse.ArgumentParser(description='Gene imputation for unexpressed genes')
parser.add_argument('--batch_size', type=int, help='batch size (64 standard, 32 for uniform-mask paths)')
parser.add_argument('--num_workers', type=int, default=8, help='number of workers for data loader')
parser.add_argument('--seed', type=int, help='random seed (default 2024) and output seed override')
parser.add_argument('--sample', '--test_sample', dest='test_sample', help='sample name (MISC1 standard, MISC2 uniform)')
parser.add_argument('--device', type=str, default='cuda:0', help='device to use')

# Data paths
parser.add_argument('--adata_path', help='Expression H5AD, optionally pre-masked')
parser.add_argument('--patches_path', help='Image patch H5')
parser.add_argument('--resize_images', action='store_true')
parser.add_argument('--data_dir', type=str, default='hest_data', help='data directory')
parser.add_argument('--data_subdir', type=str, default='st_healthy_6k_v1', help='data subdirectory')
parser.add_argument('--patches_dir', type=str, default='hest_data/patches', help='patches directory')
parser.add_argument('--vocabulary_path', default='hest_data/vocabulary_healthy_3k.json', help='vocabulary file path')

# Model paths
parser.add_argument('--checkpoint_path', help='Full SpatialTIP checkpoint')
parser.add_argument('--vocab_size', type=int, default=20938)
parser.add_argument('--max_seq_len', type=int, default=6001)
parser.add_argument('--tissue_type', type=int, default=5)
parser.add_argument('--model_dir', help='override the model directory')
parser.add_argument('--model_name', help='model filename')

# Output paths
parser.add_argument('--output_path', help='Prediction H5AD')
parser.add_argument('--output_dir', help='output directory')

# Pre-masked inputs use the same prediction loop.
parser.add_argument('--mask_ratio', '--test_mask_prob', dest='test_mask_prob', type=float,
                    help='select Uniform input files or label a custom EDM run')
parser.add_argument('--masked_data_subdir', help='uniform-mask input subdirectory')
parser.add_argument('--edm', action='store_true', help='use EDM paths for a custom pre-masked H5AD without config.json')


def parse_args(argv=None):
    args = parser.parse_args(argv)
    config = edm_config(args.adata_path)
    edm = args.edm or bool(config)
    masked = not edm and (args.test_mask_prob is not None or args.masked_data_subdir is not None)
    args.test_sample = args.test_sample or config.get('sample') or ('MISC2' if masked else 'MISC1')
    output_seed = args.seed if args.seed is not None else config.get('seed', 2024)
    if args.seed is None:
        args.seed = 2024
    if args.batch_size is None:
        args.batch_size = 32 if masked else 64
    if args.batch_size < 1:
        parser.error('batch_size must be positive')

    if masked:
        ratio = args.test_mask_prob if args.test_mask_prob is not None else 1.0
        name = f'{args.test_sample}_{ratio}.h5ad'
        subdir = args.masked_data_subdir or f'st_healthy_6k_masked_{args.seed}'
        args.adata_path = args.adata_path or os.path.join(args.data_dir, subdir, name)
        directory = result_dir('uniform', args.test_sample, args.seed, ratio)
        args.model_dir = args.model_dir or ('spatialtip_model' if args.model_name else directory)
        args.model_name = args.model_name or 'finetune.pt'
    else:
        args.model_dir = args.model_dir or 'spatialtip_model'
        args.model_name = args.model_name or 'spatialtip_hest_healthy_3k.pt'
        if edm:
            if not args.adata_path or args.masked_data_subdir:
                parser.error('EDM requires --adata_path and cannot use --masked_data_subdir')
            ratio = args.test_mask_prob if args.test_mask_prob is not None else config.get('ratio')
            if ratio is None and not (args.output_path or args.output_dir):
                parser.error('Specify --mask_ratio or an output path for EDM without a prepared ratio')
            directory = result_dir('edm', args.test_sample, output_seed, ratio)
        else:
            directory = result_dir('standard', args.test_sample, args.seed)
        name = 'prediction.h5ad' if edm else f'{args.test_sample}_imputed.h5ad'
    # Keep the original filenames when an output directory is supplied explicitly.
    if not args.output_path:
        args.output_path = os.path.join(args.output_dir, name) if args.output_dir else os.path.join(directory, 'prediction.h5ad')
    return args


def data_loader_fn(args):
    adata_path = args.adata_path or os.path.join(args.data_dir, args.data_subdir, f'{args.test_sample}.h5ad')
    patches_path = args.patches_path or os.path.join(args.patches_dir, f'{args.test_sample}.h5')
    # Rebuild a missing prepared input only when its frozen EDM metadata exists.
    if args.adata_path and not Path(adata_path).exists() and Path(adata_path).with_name('config.json').is_file():
        from experiments.edm.prepare import materialize
        materialize(Path(adata_path).parent, adata_path)

    dataset = SpatialTIPData(
        adata_path=adata_path,
        patches_path=patches_path,
        vocabulary_path=args.vocabulary_path,
        resize_images=args.resize_images
    )

    test_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=False
    )

    return test_loader


def main():
    args = parse_args()

    print('Start imputing!')
    print(f'Test sample: {args.test_sample}')

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')

    # Set random seeds
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Load data
    test_loader = data_loader_fn(args)

    # Load model
    model = SpatialTIPModel(vision_model='vit_large_patch16_224', vocab_size=args.vocab_size,
                            max_seq_len=args.max_seq_len, tissue_type=args.tissue_type,
                            vision_checkpoint=None).to(device)

    model_path = args.checkpoint_path or os.path.join(args.model_dir, args.model_name)
    print(f'Model path: {model_path}')

    state_dict = torch.load(model_path, map_location='cpu')
    new_state_dict = {k.replace('module.', '').replace('stGPT.', 'spatialtip.', 1): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict)
    print('Model loaded!')

    # Imputation
    imputed_gene_expression = []
    model.eval()

    tqdm_object = tqdm.tqdm(test_loader, total=len(test_loader))
    for batch in tqdm_object:
        batch = {k: v.to(device) for k, v in batch.items()
                 if k in ["gene_exp", "image", "barcode", "gene_id", "tissue"]}
        batch['gene_id'] = tokenize_batch(batch['gene_id'], append_cls=True, cls_id=0)
        batch['labels'] = batch['gene_exp'].clone().detach()
        batch['gene_exp'][batch['gene_exp'] == 0] = -1

        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=device.type == 'cuda'):
                decoded_gene_expression = model(batch, mode='test')

        imputed_gene_expression.append(decoded_gene_expression.float().cpu().detach().numpy())

    imputed_gene_expression = np.concatenate(imputed_gene_expression, axis=0)

    # Save results
    adata = test_loader.dataset.adata
    adata.X = imputed_gene_expression

    output_path = args.output_path
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    adata.write(output_path, compression='gzip')
    print(f'Results saved to: {output_path}')


if __name__ == '__main__':
    main()
