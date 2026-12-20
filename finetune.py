import argparse
import json
import os
import random
from pathlib import Path

import h5py
import numpy as np
import scanpy as sc
import scipy.sparse as sp
import torch
import torch.distributed as dist
import torch.optim as optim
import tqdm
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from dataset import SpatialTIPData, align_to_patches, patch_index
from result_paths import edm_config, result_dir
from scBERT.utils import CosineAnnealingWarmupRestarts
from spatialtip_model import SpatialTIPModel
from utils import cleanup, AvgMeter, get_lr, get_reduced, mlm_mask, tokenize_batch


parser = argparse.ArgumentParser(description='Fine-tune SpatialTIP on standard, Uniform or EDM input')
parser.add_argument('--batch_size', type=int, default=32, help='input batch size for training')
parser.add_argument('--num_workers', type=int, default=8, help='number of workers for data loader')
parser.add_argument('--keep_partial_train_batch', action='store_true', help='Keep the final equal-size per-rank partial batch for small DDP datasets')
parser.add_argument('--save_dir', help='override the fine-tuning output directory')
parser.add_argument('--epochs', type=int, default=60, help='number of epochs to train')
parser.add_argument('--learning_rate', type=float, default=1e-4, help='learning rate')
parser.add_argument('--seed', type=int, help='training seed (default: 2024)')
parser.add_argument('--train_mask_prob', type=float, default=0.6, help='train mask prob')
parser.add_argument('--validation_mask_prob', type=float, default=0.6, help='validation nonzero mask probability')
parser.add_argument('--zero_mask_prob', type=float, default=0.05, help='training mask probability for zero values')
parser.add_argument('--validation_zero_mask_prob', type=float, default=0.05, help='fixed validation mask probability for zero values')
parser.add_argument('--contrastive_weight', type=float, default=0.5, help='FT contrastive loss weight')
parser.add_argument('--mask_ratio', '--test_mask_prob', type=float, help='Uniform mask ratio or prepared EDM ratio')
parser.add_argument('--sample', '--finetune_sample', help='sample ID')
parser.add_argument('--tissue_type', type=int, default=5, help='tissue type, default for healthy')
parser.add_argument('--vocab_size', type=int, default=20938, help='total gene number, default for healthy')
parser.add_argument('--max_seq_len', type=int, default=6001, help='gene number in one spot, plus one for [cls] token, default for healthy')
parser.add_argument('--adata_path', help='original H5AD or prepared EDM input')
parser.add_argument('--patches_path', help='image patch H5')
parser.add_argument('--vocabulary_path', default='hest_data/vocabulary_healthy_3k.json')
parser.add_argument('--checkpoint_path', default='spatialtip_model/spatialtip_hest_healthy_3k.pt')
parser.add_argument('--heldout_path', help='EDM boolean holdout NPZ paired with --adata_path')
parser.add_argument('--resize_images', action='store_true', help='Resize native HD patches to 224 with bilinear interpolation')
parser.add_argument('--max_steps', type=int, default=None)
parser.add_argument('--run_mode', choices=['smoke', 'pilot', 'formal'], default='formal', help='full fine-tuning by default')
parser.add_argument('--skip_save', action='store_true', help='Distributed smoke without duplicate weight file')


def parse_args(argv=None):
    args = parser.parse_args(argv)
    config = edm_config(args.adata_path)
    prepared = (args.adata_path and Path(args.adata_path).name == 'input.h5ad'
                and Path(args.adata_path).with_name('heldout.npz').is_file())
    if (config or prepared) and not args.heldout_path:
        parser.error('Prepared EDM input requires --heldout_path')
    if args.heldout_path and not args.adata_path:
        parser.error('--heldout_path requires --adata_path')
    args.sample = args.sample or config.get('sample', 'MISC1')
    output_seed = args.seed if args.seed is not None else config.get('seed', 2024)
    if args.seed is None:
        args.seed = 2024

    if args.heldout_path:
        args.mode = 'edm'
        if args.mask_ratio is None:
            args.mask_ratio = config.get('ratio', 0.2)
    elif args.mask_ratio is not None:
        args.mode = 'uniform'
    else:
        args.mode = 'standard'

    directory = result_dir(args.mode, args.sample, output_seed, args.mask_ratio)
    if not args.save_dir:
        args.save_dir = directory if args.run_mode == 'formal' else os.path.join(directory, args.run_mode)
    args.patches_path = args.patches_path or f'hest_data/patches/{args.sample}.h5'
    args.adata_path = args.adata_path or f'hest_data/st_healthy_6k_v1/{args.sample}.h5ad'
    if args.mask_ratio is not None and not 0 <= args.mask_ratio <= 1:
        parser.error('mask ratio must be in [0, 1]')
    if args.run_mode == 'smoke':
        args.epochs = 1
        args.max_steps = min(args.max_steps or 2, 2)
        args.batch_size = min(args.batch_size, 2)
        args.skip_save = True
    if not all(0 <= value <= 1 for value in [args.train_mask_prob, args.validation_mask_prob, args.zero_mask_prob, args.validation_zero_mask_prob]) or args.contrastive_weight < 0:
        raise ValueError('mask probabilities must be in [0,1] and contrastive_weight nonnegative')
    if args.epochs < 1 or args.batch_size < 1 or (args.max_steps is not None and args.max_steps < 1):
        raise ValueError('epochs, batch_size and max_steps must be positive')

    return args


def generate_mask(mask_prob, adata_path, adata_save_path, mask_save_path, patches_path):
    adata = sc.read_h5ad(adata_path)
    with h5py.File(patches_path, 'r') as patches:
        adata = align_to_patches(adata, patch_index(patches))
    matrix = adata.X.toarray()
    mask = np.ones(matrix.shape)
    for i in range(matrix.shape[0]):
        non_zero_indices = np.where(matrix[i] != 0)[0]

        mask_count = int(mask_prob * len(non_zero_indices))

        mask_indices = np.random.choice(non_zero_indices, mask_count, replace=False)

        mask[i][mask_indices] = 0

    masked_matrix = matrix * mask

    adata.X = sp.csr_matrix(masked_matrix)
    adata.write(adata_save_path)
    sp.save_npz(mask_save_path, sp.csr_matrix(mask))


def prepare_input(args, is_master):
    if args.mode == 'uniform':
        name = f'{args.sample}_{args.mask_ratio}'
        panel = Path(f'hest_data/st_healthy_6k_masked_{args.seed}') / f'{name}.h5ad'
        mask = Path(f'hest_data/masks_healthy_6k_{args.seed}') / f'{name}_mask.npz'
        if panel.resolve() == Path(args.adata_path).resolve():
            raise ValueError('Uniform masking requires the original unmasked panel')
        if is_master:
            panel.parent.mkdir(parents=True, exist_ok=True)
            mask.parent.mkdir(parents=True, exist_ok=True)
            generate_mask(args.mask_ratio, args.adata_path, panel, mask, args.patches_path)
        args.adata_path, args.heldout_path = str(panel), str(mask)
    elif args.mode == 'edm' and is_master and not Path(args.adata_path).exists():
        from experiments.edm.prepare import materialize
        materialize(Path(args.adata_path).parent, args.adata_path)


def data_loader_fn(args):
    hest_dataset = SpatialTIPData(
        adata_path=args.adata_path, patches_path=args.patches_path,
        vocabulary_path=args.vocabulary_path, heldout_path=args.heldout_path,
        resize_images=args.resize_images, uniform_mask=args.mode == 'uniform',
    )

    train_size = int(0.8 * len(hest_dataset))
    test_size = len(hest_dataset) - train_size

    print(f"Train size: {train_size}, Test size: {test_size}")

    train_dataset, test_dataset = torch.utils.data.random_split(hest_dataset, [train_size, test_size], generator=torch.Generator().manual_seed(args.seed))

    train_sampler = torch.utils.data.distributed.DistributedSampler(train_dataset, shuffle=True)
    test_sampler = torch.utils.data.distributed.DistributedSampler(test_dataset, shuffle=False)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, num_workers=args.num_workers, sampler=train_sampler, pin_memory=True, drop_last=not args.keep_partial_train_batch)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, num_workers=args.num_workers, sampler=test_sampler, pin_memory=True, drop_last=False)

    return train_loader, test_loader


def prepare_batch(batch, zero_prob, nonzero_prob):
    batch['gene_id'] = tokenize_batch(batch['gene_id'], append_cls=True, cls_id=0)
    heldout = batch.get('heldout')
    expression = batch['gene_exp']
    if heldout is not None:
        # Exclude evaluation targets from dynamic masking and reconstruction loss.
        expression = expression.masked_fill(heldout, -2)
    masked, labels = mlm_mask(expression, mask_token_id=-1, mask_prob_zero=zero_prob,
                              mask_prob_nonzero=nonzero_prob)
    batch['gene_exp'] = masked if heldout is None else masked.masked_fill(heldout, -1)
    batch['labels'] = labels
    return batch


def train_epoch(model, train_loader, optimizer, args, lr_scheduler, scaler):
    loss_meter = AvgMeter()
    tqdm_object = tqdm.tqdm(train_loader, total=len(train_loader), disable=dist.get_rank() != 0)

    for step, batch in enumerate(tqdm_object):
        if args.max_steps is not None and step >= args.max_steps:
            break
        batch = {key: value.cuda() for key, value in batch.items()}
        batch = prepare_batch(batch, args.zero_mask_prob, args.train_mask_prob)

        with torch.amp.autocast('cuda'):
            loss = model(batch, method='reconstruction' if args.contrastive_weight == 0 else 'contrastive')

        optimizer.zero_grad()

        scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()

        count = batch['gene_exp'].size(0)
        loss_meter.update(loss.item(), count)

        tqdm_object.set_postfix(train_loss=loss_meter.avg, lr=get_lr(optimizer))

    lr_scheduler.step()

    return loss_meter


def test_epoch(model, test_loader, args):
    torch.manual_seed(args.seed + 10000 + dist.get_rank())
    torch.cuda.manual_seed(args.seed + 10000 + dist.get_rank())
    loss_meter = AvgMeter()
    tqdm_object = tqdm.tqdm(test_loader, total=len(test_loader), disable=dist.get_rank() != 0)
    for step, batch in enumerate(tqdm_object):
        if args.max_steps is not None and step >= args.max_steps:
            break
        batch = {key: value.cuda() for key, value in batch.items()}
        batch = prepare_batch(batch, args.validation_zero_mask_prob, args.validation_mask_prob)

        with torch.amp.autocast('cuda'):
            loss = model(batch, method='reconstruction' if args.contrastive_weight == 0 else 'contrastive')

        count = batch['gene_exp'].size(0)
        loss_meter.update(loss.item(), count)

        tqdm_object.set_postfix(val_loss=loss_meter.avg)

    return loss_meter


def main():
    args = parse_args()
    dist.init_process_group(backend='nccl', init_method='env://')
    rank = dist.get_rank()
    is_master = rank == 0
    local_rank = int(os.environ['LOCAL_RANK'])
    current_device = local_rank
    torch.cuda.set_device(current_device)

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    test_sample = args.sample
    if is_master:
        print(f'Fine-tuning {test_sample} ({args.mode}), output: {args.save_dir}')
    prepare_input(args, is_master)
    dist.barrier()
    train_loader, test_loader = data_loader_fn(args)
    if not len(train_loader):
        raise ValueError('No training batches. Reduce --batch_size or use --keep_partial_train_batch.')

    model = SpatialTIPModel(vision_model='vit_large_patch16_224',
                            vocab_size=args.vocab_size,
                            max_seq_len=args.max_seq_len,
                            tissue_type=args.tissue_type,
                            vision_checkpoint=None,
                            contrastive_weight=args.contrastive_weight).cuda(current_device)


    print('Model Path:', args.checkpoint_path)
    stat_dict = torch.load(args.checkpoint_path, map_location='cpu')
    stat_dict = {k.removeprefix('module.').replace('stGPT.', 'spatialtip.', 1): v for k, v in stat_dict.items()}
    model.load_state_dict(stat_dict, strict=True)
    del stat_dict

    model = DDP(model, device_ids=[current_device], find_unused_parameters=True)
    print('Load model!')

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    scaler = torch.amp.GradScaler('cuda')
    scheduler = CosineAnnealingWarmupRestarts(
        optimizer,
        first_cycle_steps=30,
        cycle_mult=2,
        max_lr=args.learning_rate,
        min_lr=5e-5,
        warmup_steps=2,
        gamma=0.98
    )

    args.world_size = dist.get_world_size()
    best_loss = float('inf')
    best_epoch = 0
    stop_training = torch.tensor(0).cuda()

    for epoch in range(args.epochs):
        if is_master:
            print(f"Epoch: {epoch + 1} | Sample: {test_sample} | Run mode: {args.run_mode}")

        train_loader.sampler.set_epoch(epoch)

        model.train()
        train_loss = train_epoch(model, train_loader, optimizer, args, lr_scheduler=scheduler, scaler=scaler)

        train_loss = get_reduced(train_loss.avg, current_device, 0, args.world_size)

        model.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=[current_device]):
            test_loss = test_epoch(model, test_loader, args)

        val_loss = get_reduced(test_loss.avg, current_device, 0, args.world_size)

        if is_master:
            print(f'Epoch {epoch + 1} | Train Loss {train_loss} | Test Loss {val_loss}')

        if is_master and val_loss < best_loss:
            best_loss = val_loss
            best_epoch = epoch + 1

            os.makedirs(args.save_dir, exist_ok=True)
            if not args.skip_save:
                torch.save(model.module.state_dict(), os.path.join(args.save_dir, 'finetune.pt'))
            print("Best validation loss: {}; checkpoint saved: {}".format(best_loss, not args.skip_save))

        dist.barrier()
        if is_master and epoch + 1 - best_epoch == 10:
            print("Early stopping triggered")
            stop_training.fill_(1)

        dist.broadcast(stop_training, src=0)

        if stop_training.item() == 1:
            break

    if is_master:
        print(f"Sample: {test_sample} | Best Epoch: {best_epoch} | Best Loss: {best_loss}")
        os.makedirs(args.save_dir, exist_ok=True)
        Path(args.save_dir, 'training_status.json').write_text(json.dumps({
            'completed': True, 'smoke_only': args.run_mode == 'smoke', 'step_limited': args.max_steps is not None,
            'epochs_completed': epoch+1, 'best_epoch': best_epoch, 'best_validation_loss':best_loss,
            'world_size':args.world_size, 'batch_per_gpu':args.batch_size,
            'peak_allocated_GiB_rank0':torch.cuda.max_memory_allocated()/2**30,
            'configuration':vars(args)}, indent=2))
    cleanup()


if __name__ == '__main__':
    main()
