"""Join historical blk23 task metrics with rates from cached-feature coding."""
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
ROOT=PROJECT/'logs/orfc_2446/dinov3_blk23_cached_rate'
HIST=PROJECT/'logs/orfc_2446/dinov3_blk23_recovered_summary.csv'


def main():
    rows=[]
    for raw in csv.DictReader(HIST.open()):
        K,e=int(raw['K']),int(raw['e'])
        row={'K':K,'e':e,'weight':raw['weight'],'ade_miou':float(raw['ade_miou']),
             'nyu_rmse':float(raw['nyu_rmse']),'nyu_abs_rel':float(raw['nyu_abs_rel']),
             'nyu_a1':float(raw['nyu_a1']),
             'ade_historical_bpfp':float(raw['ade_bpfp']),'nyu_historical_bpfp':float(raw['nyu_bpfp']),
             'ade_historical_log':raw['ade_log'],'nyu_historical_log':raw['nyu_log']}
        for task,n in [('ade',2000),('nyu',654)]:
            path=ROOT/f'{task}_K{K}_e{e}.json'
            if not path.exists():continue
            d=json.loads(path.read_text())
            if d['sample_count']!=n or len(d['records'])!=n or d['artifact']!=raw['weight']:
                raise ValueError(f'Incomplete or mismatched cache coding result {path}')
            digest=hashlib.sha256(Path(raw['weight']).read_bytes()).hexdigest()
            if d['artifact_sha256']!=digest:raise ValueError(f'Weight changed: {path}')
            if not np.isfinite([d['bpp'],d['bpfp']]).all():raise ValueError(f'Non-finite rate: {path}')
            row.update({f'{task}_bpp':d['bpp'],f'{task}_bpfp':d['bpfp'],
                        f'{task}_samples':n,f'{task}_cached_rate_result':str(path)})
        rows.append(row)
    fields=['K','e','ade_bpfp','ade_bpp','ade_miou','nyu_bpfp','nyu_bpp','nyu_rmse',
            'nyu_abs_rel','nyu_a1','ade_historical_bpfp','nyu_historical_bpfp',
            'ade_samples','nyu_samples','weight','ade_historical_log','nyu_historical_log',
            'ade_cached_rate_result','nyu_cached_rate_result']
    ROOT.mkdir(parents=True,exist_ok=True)
    for name,is_json in [('summary.json',True),('summary.csv',False)]:
        with tempfile.NamedTemporaryFile('w',dir=ROOT,delete=False,newline='') as f:
            tmp=f.name
            if is_json:json.dump(rows,f,indent=2);f.write('\n')
            else:
                writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        os.replace(tmp,ROOT/name)
    print(f'Updated {ROOT}/summary.csv; historical metrics and newly coded CTC rates are distinct',flush=True)


if __name__=='__main__':main()
