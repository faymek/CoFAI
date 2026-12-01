"""Cache float32 DINOv3 tail outputs for the existing blk05 ADE features."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from cofai.backbone.timm import Dinov3TimmBackbone

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
FEATURES = Path(os.environ.get('ORFC_FEATURES_ROOT', PROJECT / 'features/train')).expanduser()
ROOT = FEATURES / 'dinov3_vitl16_ade5k_orfc_slot6'
BACKBONE = PROJECT / 'weights/dinov3/backbone/dinov3_vitl16_pretrain_lvd1689m.safetensors'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['prepare', 'worker', 'finalize'])
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    split = json.loads((ROOT / 'split.json').read_text())
    names = split['train'] + split['validation']
    meta = {'split_sha256':split['split_sha256'], 'names':names,
            'shape':[len(names),1381,1024], 'dtype':'float32',
            'backbone':str(BACKBONE), 'slot':6, 'grid':[32,43],
            'target':'blocks_6_23_then_final_layernorm', 'shards':args.shards}
    meta_path, data_path = ROOT / 'teacher_meta.json', ROOT / 'teacher_fp32.npy'
    if args.action == 'prepare':
        if meta_path.exists():
            if json.loads(meta_path.read_text()) != meta or not data_path.exists():
                raise ValueError('Existing teacher cache metadata differs')
        else:
            if data_path.exists():
                raise FileExistsError(data_path)
            array = np.lib.format.open_memmap(data_path, mode='w+', dtype='float32', shape=tuple(meta['shape']))
            del array
            meta_path.write_text(json.dumps(meta)+'\n')
        print(f'teacher cache prepared: {meta["shape"]}, split {meta["split_sha256"]}', flush=True)
        return
    if json.loads(meta_path.read_text()) != meta:
        raise ValueError('Teacher cache metadata does not match split and grid')
    if args.action == 'finalize':
        for shard in range(args.shards):
            marker = ROOT / f'teacher_shard_{shard}.done'
            if not marker.exists() or marker.read_text().strip() != meta['split_sha256']:
                raise RuntimeError(f'Teacher shard {shard} incomplete')
        (ROOT / 'teacher_ready.json').write_text(json.dumps({'split_sha256':meta['split_sha256']})+'\n')
        print('teacher cache complete', flush=True)
        return
    if not 0 <= args.shard < args.shards:
        raise ValueError('Invalid shard')
    marker = ROOT / f'teacher_shard_{args.shard}.done'
    if marker.exists() and marker.read_text().strip() == meta['split_sha256']:
        print(f'shard {args.shard} already complete', flush=True)
        return
    device = torch.device('cuda:0')
    backbone = Dinov3TimmBackbone(model_size='large', img_size=512, patch_size=16,
        dynamic_size=True, slot=6, n_last_blocks=1, cast_dtype='float32', pretrained=False,
        ckpt_path=str(BACKBONE), device=str(device)).eval()
    tail = backbone.build_frozen_tail(5, (32,43), device)
    del backbone
    root = Path(split['feature_root'])
    mmap = np.load(data_path, mmap_mode='r+')
    indices = list(range(args.shard, len(names), args.shards))
    with torch.inference_mode():
        for start in tqdm(range(0, len(indices), args.batch_size), desc=f'teacher{args.shard}'):
            batch = indices[start:start+args.batch_size]
            x = torch.from_numpy(np.stack([np.load(root/names[i]) for i in batch])).to(device)
            y = tail(x).float().cpu().numpy()
            for j, idx in enumerate(batch):
                mmap[idx] = y[j]
    mmap.flush()
    temporary = marker.with_suffix('.tmp')
    temporary.write_text(meta['split_sha256']+'\n')
    os.replace(temporary, marker)
    print(f'teacher shard {args.shard} complete: {len(indices)} images', flush=True)


if __name__ == '__main__':
    main()
