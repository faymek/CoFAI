"""Compute per-image real-rANS rates from the original blk23 replay cache.

No backbone or downstream task head is executed.  The historical task metrics
remain those in the replay logs.  This measures the current CTC codec format,
which differs from the historical concatenated-dataset rANS stream.
"""
import argparse
import hashlib
import json
import os
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from cofai.latent_codecs.orfc import OrthoRotationFeatureCodec

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
CACHE = PROJECT/'features/dinov3_vitl16_slot24'
WEIGHTS = PROJECT/'weights/orfc_2446_dinov3/release'
OUT = PROJECT/'logs/orfc_2446/dinov3_blk23_cached_rate'


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--K',type=int,required=True)
    p.add_argument('--embedding-dim',type=int,required=True)
    p.add_argument('--task',choices=['ade','nyu'],required=True)
    p.add_argument('--limit',type=int,default=0)
    p.add_argument('--batch-size',type=int,default=4)
    args=p.parse_args()
    dataset='semseg' if args.task=='ade' else 'depth'
    expected=2000 if args.task=='ade' else 654
    root=CACHE/dataset
    tokens=sorted((root/'tokens').glob('*.npy'))
    if len(tokens)!=expected:
        raise ValueError(f'Expected {expected} cached {dataset} feature files, got {len(tokens)}')
    if args.limit:tokens=tokens[:args.limit]
    artifact=WEIGHTS/f'blk23_K{args.K}_e{args.embedding_dim}.npz'
    codec=OrthoRotationFeatureCodec(str(artifact)).cuda().eval()
    buckets=defaultdict(list)
    for path in tokens:
        feat=np.load(path,mmap_mode='r')
        if feat.ndim!=2 or feat.shape[1]!=codec.feat_dim or feat.dtype!=np.float32:
            raise ValueError(f'Invalid cached feature {path}: {feat.shape}, {feat.dtype}')
        meta_path=root/'meta'/f'{path.stem}.npz'
        with np.load(meta_path,allow_pickle=True) as meta:
            img=Path(str(np.asarray(meta['img_path']).reshape(-1)[0]))
            grid=np.asarray(meta['token_hw']).reshape(-1)
            if feat.shape[0] != int(grid[0])*int(grid[1])+codec.n_prefix:
                raise ValueError(f'Token grid mismatch: {path}')
        with Image.open(img) as image: w,h=image.size
        buckets[feat.shape[0]].append((path,img,h,w))
    records=[]
    started=time.time()
    with torch.inference_mode(), tqdm(total=len(tokens),desc=f'{args.task} K{args.K}e{args.embedding_dim}') as bar:
        for t,items in sorted(buckets.items()):
            batch=max(1,min(args.batch_size, 40000000//(codec.G*codec.K*t)))
            for start in range(0,len(items),batch):
                group=items[start:start+batch]
                x=torch.from_numpy(np.stack([np.load(item[0]) for item in group])).cuda()
                mean,std,labels=codec._assign_labels(x)
                labels=labels.cpu()
                for i,(path,img,h,w) in enumerate(group):
                    current=labels[:,i*t:(i+1)*t]
                    strings=codec.entropy_model.compress(current)
                    stats=codec._serialize_stats(mean[i:i+1],std[i:i+1])
                    bits=(sum(map(len,strings))+len(stats))*8
                    if len(records)==0:
                        reference=codec.compress(x[i:i+1])
                        refbits=sum(len(stream[0]) for streams in reference['strings'].values() for stream in streams)*8
                        if bits!=refbits:
                            raise AssertionError(f'Per-image byte count differs: {bits} vs {refbits}')
                    records.append({'cached_feature':str(path),'file':str(img),'height':h,'width':w,
                                    'tokens':t,'bits':bits,'bpp':bits/(h*w),
                                    'bpfp':bits/(t*codec.feat_dim)})
                bar.update(len(group))
    records.sort(key=lambda r:r['cached_feature'])
    result={'task':args.task,'K':args.K,'e':args.embedding_dim,'sample_count':len(records),
            'bpp':float(np.mean([x['bpp'] for x in records])),
            'bpfp':float(np.mean([x['bpfp'] for x in records])),
            'bitstream':'current CTC per-image per-group rANS with float32 normalization stats',
            'feature_provenance':'original historical blk23 offline replay cache',
            'artifact':str(artifact),'artifact_sha256':sha256(artifact),
            'elapsed_s':time.time()-started,'records':records}
    OUT.mkdir(parents=True,exist_ok=True)
    dest=OUT/f'{args.task}_K{args.K}_e{args.embedding_dim}{"_smoke" if args.limit else ""}.json'
    with tempfile.NamedTemporaryFile('w',dir=OUT,delete=False) as f:
        temporary=f.name; json.dump(result,f,indent=2);f.write('\n')
    os.replace(temporary,dest)
    print(f'{dest}: n={len(records)} BPP={result["bpp"]:.6f} BPFP={result["bpfp"]:.6f}',flush=True)


if __name__=='__main__':main()
