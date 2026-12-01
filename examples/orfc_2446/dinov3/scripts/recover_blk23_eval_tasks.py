"""Recover full-dataset blk23 replay metrics from the original console logs.

The historical replay logs contain BPFP and task metrics, but not BPP. Keep BPP
empty rather than combining these results with the separate 64-image profile.
"""
import ast
import csv
import os
import hashlib
import re
from pathlib import Path


ROOT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
LOGS = ROOT / 'examples/orfc_2446/dinov3/logs/eval_tasks'
WEIGHTS = ROOT / 'weights/orfc_2446_dinov3'
DEST = ROOT / 'logs/orfc_2446/dinov3_blk23_recovered_summary.csv'
CONFIGS = [(16, 32), (256, 32), (1024, 32), (512, 16),
           (1024, 16), (64, 8), (256, 8), (512, 8)]


def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()


def main():
    rows = []
    for k, e in CONFIGS:
        stem = (f'blk23_K{k}_emb{e}_bt1024_ws_split_reg_cls_patch_'
                'tau0.5_lr0.0003_ep100_n5000_s42')
        original = WEIGHTS / f'{stem}.npz'
        released = WEIGHTS / 'release' / f'blk23_K{k}_e{e}.npz'
        if digest(original) != digest(released):
            raise ValueError(f'Release artifact differs from replay artifact: {released}')
        row = {'K': k, 'e': e, 'weight': str(released)}
        for task, prefix, samples in [('semseg', 'ade', 2000), ('depth', 'nyu', 654)]:
            path = LOGS / f'{task}_{stem}.log'
            lines = path.read_text(errors='replace').replace('\r', '\n').splitlines()
            if not any(f'{samples}/{samples}' in line for line in lines):
                raise ValueError(f'Missing full dataset progress: {path}')
            rates = [line for line in lines if '[replay] rate=rans_real' in line]
            results = [line for line in lines if '[replay]' in line and ' -> ' in line]
            if not rates or not results:
                raise ValueError(f'Missing completed real-rANS result: {path}')
            rate = re.search(r'BPFP=([0-9.]+)', rates[-1])
            match = re.search(r': (\{.*\}) -> ', results[-1])
            if not rate or not match:
                raise ValueError(f'Invalid result format: {path}')
            metric = ast.literal_eval(match.group(1))
            row.update({f'{prefix}_bpfp': float(rate.group(1)), f'{prefix}_bpp': '',
                        f'{prefix}_samples': samples, f'{prefix}_log': str(path)})
            if task == 'semseg':
                row['ade_miou'] = metric['mIoU']
            else:
                row['nyu_rmse'], row['nyu_abs_rel'], row['nyu_a1'] = (
                    metric['rmse'], metric['abs_rel'], metric['a1'])
        rows.append(row)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with DEST.open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Wrote {len(rows)} verified configurations to {DEST}')


if __name__ == '__main__':
    main()
