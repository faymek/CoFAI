"""Collect completed ADE5k ORFC real-bitstream DINOv3 blk05 results."""
import csv
import fcntl
import json
import os
import tempfile
from pathlib import Path

from result_complete import is_complete

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
ROOT = PROJECT / 'logs/orfc_2446/dinov3_ade5k_slot6/eval'
CONFIGS = [(4, 0.5), (8, 3), (16, 5), (256, 40)]


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with (ROOT/'.summary.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = []
        for K, lmbda in CONFIGS:
            row = {'K': K, 'e': 32, 'lambda': lmbda, 'normalization': 'split_reg2_rest'}
            for task in ('ade','nyu','det'):
                path = ROOT/f'{task}_K{K}_e32_l{lmbda:g}_reg2rest'/'result.json'
                if not is_complete(path, task):
                    continue
                d=json.loads(path.read_text());m=d['results']
                row.update({f'{task}_bpfp':m['bpfp'], f'{task}_bpp':m['bpp'],
                            f'{task}_samples':len(d['records']), f'{task}_result':str(path)})
                if task == 'ade': row['ade_miou'] = m['semseg_mIoU']
                elif task == 'nyu':
                    row.update(nyu_rmse=m['depth_rmse'], nyu_abs_rel=m['depth_abs_rel'], nyu_a1=m['depth_a1'])
                else: row.update(det_ap=m['det_AP'], det_ap50=m['det_AP50'])
            rows.append(row)
        fields=['K','e','lambda','normalization','ade_bpfp','ade_bpp','ade_miou','ade_samples',
                'nyu_bpfp','nyu_bpp','nyu_rmse','nyu_abs_rel','nyu_a1','nyu_samples',
                'det_bpfp','det_bpp','det_ap','det_ap50','det_samples','ade_result','nyu_result','det_result']
        for name, as_json in [('summary.json',True),('summary.csv',False)]:
            with tempfile.NamedTemporaryFile('w',dir=ROOT,delete=False,newline='') as out:
                temporary=out.name
                if as_json: json.dump(rows,out,indent=2);out.write('\n')
                else:
                    writer=csv.DictWriter(out,fieldnames=fields);writer.writeheader();writer.writerows(rows)
            os.replace(temporary,ROOT/name)
    print(f'Updated {ROOT}/summary.csv',flush=True)


if __name__ == '__main__':
    main()
