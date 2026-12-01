"""Create a reproducible train/validation split of the existing ADE 5k features."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
FEATURES = Path(os.environ.get('ORFC_FEATURES_ROOT', PROJECT / 'features/train')).expanduser()
ROOT = FEATURES / 'dinov3_vitl16_ade/blk05'
OUT = FEATURES / 'dinov3_vitl16_ade5k_orfc_slot6'


def main():
    files = sorted(ROOT.glob('*.npy'))
    if len(files) != 5000:
        raise ValueError(f'Expected 5000 ADE features, found {len(files)}')
    for f in files:
        array = np.load(f, mmap_mode='r')
        if array.shape != (1381, 1024) or array.dtype != np.float32:
            raise ValueError(f'Invalid feature {f}: {array.shape}, {array.dtype}')
    names = [f.name for f in files]
    order = np.random.RandomState(42).permutation(len(names))
    val = [names[int(i)] for i in order[:50]]
    train = [names[int(i)] for i in order[50:]]
    payload = {'seed': 42, 'n_val': 50, 'feature_root': str(ROOT),
               'original_image_size': [512, 683], 'padding': 'bottom_right',
               'token_grid': [32, 43], 'train': train, 'validation': val}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    payload['split_sha256'] = digest
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'split.json'
    if target.exists() and json.loads(target.read_text()) != payload:
        raise FileExistsError(f'Existing split differs: {target}')
    target.write_text(json.dumps(payload, indent=2)+'\n')
    print(f'train={len(train)} validation={len(val)} sha256={digest} -> {target}')


if __name__ == '__main__':
    main()
