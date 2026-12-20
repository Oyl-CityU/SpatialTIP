"""Default output directories shared by fine-tuning, inference and evaluation."""
import json
import os
from pathlib import Path


def result_dir(mode, sample, seed, ratio=None):
    if not sample or sample in ('.', '..') or any(c in sample for c in '/\\:'):
        raise ValueError('Expected a sample ID, not a file path')
    name = sample if ratio is None else f'{sample}_{float(ratio)}'
    return os.path.join('Result', mode, str(int(seed)), name)


def edm_config(adata_path):
    """Recognize a prepared EDM panel without treating every explicit H5AD as EDM."""
    if not adata_path or Path(adata_path).name != 'input.h5ad':
        return {}
    path = Path(adata_path).with_name('config.json')
    if not path.is_file():
        return {}
    config = json.loads(path.read_text(encoding='utf-8'))
    if (config.get('mechanism') == 'expression_gene' or 'heldout_count' in config
            or {'sample', 'seed', 'ratio'} <= config.keys()):
        return config
    return {}
