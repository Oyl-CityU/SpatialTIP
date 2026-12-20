import os
import scanpy as sc
import json
import torch.utils
os.environ['OPENCV_IO_MAX_IMAGE_PIXELS'] = pow(2, 40).__str__()
import h5py
import torch
import numpy as np
from PIL import Image
from torchvision import transforms


def patch_index(patches_h5):
    barcodes = patches_h5['barcode'][:].reshape(-1)
    index = {b.decode() if isinstance(b, bytes) else str(b): i for i, b in enumerate(barcodes)}
    if len(index) != len(barcodes):
        raise ValueError('Duplicate patch barcodes')
    return index


def align_to_patches(adata, index, *, require_all=False):
    """Keep expression order and never subset a prepared holdout mask."""
    keep = adata.obs_names.isin(index)
    if keep.all():
        return adata
    if require_all or not keep.any():
        raise ValueError('Align expression and patch barcodes before masking')
    print(f'Excluding {(~keep).sum()} spots without image patches')
    return adata[keep].copy()


class SpatialTIPData(torch.utils.data.Dataset):
    """Dataset class for SpatialTIP model.

    Args:
        adata_path: Path to the h5ad file containing gene expression data.
        patches_path: Path to the h5 file containing image patches.
        vocabulary_path: Path to the JSON file containing gene vocabulary mapping.
        heldout_path: Optional boolean NPZ mask with True for held-out entries.
        resize_images: Resize patches to 224 x 224 before normalization.
        uniform_mask: Read a numeric Uniform keep mask instead (0 means held out).
    """

    def __init__(self, adata_path, patches_path, vocabulary_path, heldout_path=None, resize_images=False, uniform_mask=False):
        self.adata = sc.read_h5ad(adata_path)
        self.patches_h5 = h5py.File(patches_path, 'r')
        self.patch_index = patch_index(self.patches_h5)
        self.adata = align_to_patches(self.adata, self.patch_index, require_all=heldout_path is not None)
        with open(vocabulary_path, 'r') as vocab_file:
            self.vocab = json.load(vocab_file)

        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        if resize_images:
            self.transform = transforms.Compose([transforms.Resize((224, 224)), self.transform])

        self.index = self.adata.obs.index
        self.exp_mtx = self.adata.X.toarray()
        self.heldout = None
        if heldout_path is not None:
            from scipy.sparse import load_npz
            self.heldout = load_npz(heldout_path).toarray()
            if uniform_mask:
                if self.heldout.dtype == bool or not np.all((self.heldout == 0) | (self.heldout == 1)):
                    raise ValueError('Uniform requires a numeric keep mask with 0 for held-out entries')
                self.heldout = self.heldout == 0
            if self.heldout.dtype != bool or self.heldout.shape != self.adata.shape:
                raise ValueError('Expected an aligned boolean mask with True for held-out entries')
            if (self.exp_mtx[self.heldout] != 0).any():
                raise ValueError('Prepared holdout entries must be hidden in input')
        self.gene_id = np.array([self.vocab[gene] for gene in self.adata.var_names])
        self.tissue_type = self.adata.obs['tissue'].values

        self.id_spot_tran = dict(zip(range(self.exp_mtx.shape[0]), np.array(self.index)))
        self.id_spot_tran = {v: k for k, v in self.id_spot_tran.items()}

    def __getitem__(self, idx):
        item = {}
        barcode = self.index[idx]
        index = self.id_spot_tran[barcode]

        # Read patches from h5 file by barcode
        patches = self.patches_h5['img'][self.patch_index[barcode]]
        image = Image.fromarray(patches)
        image = self.transform(image)

        item['barcode'] = torch.tensor(index).float()
        item['image'] = image.clone().detach().float()
        item['gene_exp'] = torch.tensor(self.exp_mtx[idx, :]).float()
        item['gene_id'] = torch.tensor(self.gene_id).long()
        item['tissue'] = torch.tensor(self.tissue_type[idx]).long()
        if self.heldout is not None:
            item['heldout'] = torch.tensor(self.heldout[idx])

        return item

    def __len__(self):
        return self.exp_mtx.shape[0]
