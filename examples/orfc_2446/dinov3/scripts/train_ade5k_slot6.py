"""Train ORFC on ADE blk05 with a frozen DINOv3 tail and cached teacher."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from cofai.backbone.timm import Dinov3TimmBackbone
from cofai.latent_codecs.orfc_normalization import normalize_orfc_features, denormalize_orfc_features
from examples.orfc_2446.offline.artifacts import save_codec_npz
from examples.orfc_2446.offline.soft_pq import FeatureCodec, OrthogonalTransform, SoftPQ
from examples.pqfcv2.train_stage1 import temperature

PROJECT = Path(os.environ.get('PROJECT_ROOT', Path(__file__).resolve().parents[4])).expanduser()
FEATURES = Path(os.environ.get('ORFC_FEATURES_ROOT', PROJECT / 'features/train')).expanduser()
CHECKPOINTS = Path(os.environ.get('ORFC_CHECKPOINTS_ROOT', PROJECT / 'weights/orfc_2446')).expanduser()
ROOT = FEATURES / 'dinov3_vitl16_ade5k_orfc_slot6'
WEIGHTS = CHECKPOINTS / 'dinov3_vitl16_ade5k_slot6'
BACKBONE = PROJECT / 'weights/dinov3/backbone/dinov3_vitl16_pretrain_lvd1689m.safetensors'
MODE = 'split_reg2_rest'


def load_batch(indices, names, feature_root, teacher, device):
    x = np.stack([np.load(feature_root/names[i]) for i in indices])
    t = np.stack([teacher[i] for i in indices])
    return torch.from_numpy(x).to(device), torch.from_numpy(t).to(device)


def reconstruct(raw, codec):
    norm, mean, std = normalize_orfc_features(raw, mode=MODE, n_prefix=5)
    decoded, usage = codec(norm)
    return denormalize_orfc_features(decoded, mean, std, mode=MODE, n_prefix=5), usage


def export(codec, path, cfg, epoch):
    prior = codec.get_prior_pmf()
    save_codec_npz(codec, path, prior, norm_mode=MODE, n_prefix=5,
        metadata={'proposal':'ORFC-2446', 'backbone':'dinov3_vitl16', 'layer':'blk05',
                  'slot':6, 'epoch':epoch, 'split_sha256':cfg['split_sha256'],
                  'lmbda':cfg['lmbda'], 'prior_floor':0.,
                  'assignment_log_prior':codec.pq.log_prior.detach().cpu().numpy()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--K', type=int, required=True)
    p.add_argument('--lmbda', type=float, required=True)
    p.add_argument('--embedding-dim', type=int, default=32)
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--max-steps', type=int, default=0, help='Diagnostic stop; never marks an epoch complete')
    args = p.parse_args()
    if args.lmbda <= 0:
        raise ValueError('lambda must be positive for learned-rate training')
    split = json.loads((ROOT/'split.json').read_text())
    ready = json.loads((ROOT/'teacher_ready.json').read_text())
    meta = json.loads((ROOT/'teacher_meta.json').read_text())
    if ready['split_sha256'] != split['split_sha256'] or meta['split_sha256'] != split['split_sha256']:
        raise ValueError('Teacher cache split mismatch')
    names = meta['names']
    if names != split['train']+split['validation']:
        raise ValueError('Teacher cache index mismatch')
    teacher = np.load(ROOT/'teacher_fp32.npy', mmap_mode='r')
    warm = WEIGHTS/f'opq_K{args.K}_e{args.embedding_dim}_reg2rest_orth_s{args.seed}.npz'
    with np.load(warm, allow_pickle=False) as d:
        if str(d['split_sha256']) != split['split_sha256'] or str(d['norm_mode']) != MODE:
            raise ValueError('OPQ initialization split/normalization mismatch')
        rotation, books, usage = d['R'].copy(), d['codebooks'].copy(), d['usage'].copy()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device('cuda:0')
    backbone = Dinov3TimmBackbone(model_size='large', img_size=512, patch_size=16,
        dynamic_size=True, slot=6, n_last_blocks=1, cast_dtype='float32', pretrained=False,
        ckpt_path=str(BACKBONE), device=str(device)).eval()
    tail = backbone.build_frozen_tail(5, (32,43), device)
    del backbone
    pq = SoftPQ(1024//args.embedding_dim, args.K, args.embedding_dim, lmbda=args.lmbda, prior_floor=0.).to(device)
    rot = OrthogonalTransform(1024).to(device)
    rot.init_from_opq(rotation)
    with torch.no_grad():
        difference = (rot.get_rotation()-torch.from_numpy(rotation).to(device)).abs().max().item()
    print(f'OPQ to Cayley maximum difference: {difference:.6g}', flush=True)
    if difference > 1e-3:
        raise RuntimeError(f'OPQ initialization is not faithfully represented by Cayley rotation: {difference}')
    pq.init_codebooks(books)
    pq.init_prior_from_freq(usage)
    codec = FeatureCodec(pq, rot).to(device)
    optim = torch.optim.Adam(codec.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs)
    cfg = vars(args) | {'split_sha256':split['split_sha256'], 'norm_mode':MODE,
                       'n_prefix':5, 'slot':6, 'grid':[32,43], 'distortion':'post_ln',
                       'tau_start':0.5, 'tau_end':0.005, 'grad_clip':1.0,
                       'teacher_cache':'float32', 'opq_init':str(warm)}
    out = WEIGHTS/f'K{args.K}_e{args.embedding_dim}_l{args.lmbda:g}_reg2rest_postln_lr{args.lr:g}_s{args.seed}'
    if args.max_steps:
        out = out/'smoke'
    out.mkdir(parents=True, exist_ok=True)
    last = out/'last.pt'
    start, best = 0, float('inf')
    if args.resume:
        saved = torch.load(last, map_location=device, weights_only=False)
        keys = ('split_sha256','K','lmbda','embedding_dim','epochs','batch_size','lr','seed',
                'norm_mode','tau_start','tau_end','grid')
        changed = [key for key in keys if saved['config'].get(key) != cfg.get(key)]
        if changed:
            raise ValueError(f'Resume configuration mismatch: {changed}')
        codec.load_state_dict(saved['codec']); optim.load_state_dict(saved['optimizer'])
        sched.load_state_dict(saved['scheduler']); start=saved['epoch']; best=saved['best']
    elif last.exists():
        raise FileExistsError(f'{last} exists; use --resume')
    print(json.dumps(cfg, sort_keys=True), flush=True)
    feat_root = Path(split['feature_root'])
    n_train = len(split['train'])
    for epoch in range(start, args.epochs):
        began = time.time()
        codec.train()
        pq.temperature = temperature(epoch, args.epochs, 0.5, 0.005, 'exponential')
        order = np.random.RandomState(args.seed+epoch).permutation(n_train)
        totals = np.zeros(2, dtype=np.float64)
        token_type_sse = np.zeros(6, dtype=np.float64)
        for step, pos in enumerate(tqdm(range(0,n_train,args.batch_size), desc=f'epoch {epoch+1}')):
            ids = order[pos:pos+args.batch_size]
            raw, target = load_batch(ids, names, feat_root, teacher, device)
            optim.zero_grad(set_to_none=True)
            decoded, _ = reconstruct(raw, codec)
            student = tail(decoded)
            error = (student.float()-target).square()
            distortion = error.sum()
            rate = pq._last_rate * raw.shape[0] * raw.shape[1]
            loss = (rate + args.lmbda * distortion) / raw.shape[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            optim.step()
            totals += [float(distortion.detach()),float(rate.detach())]
            if args.max_steps and step+1 >= args.max_steps:
                n_tokens = sum(len(order[i:i+args.batch_size]) for i in range(0,min(pos+args.batch_size,n_train),args.batch_size))*1381
                token_type_sse[:5] += error[:, :5].detach().sum(dim=(0,2)).cpu().numpy()
                token_type_sse[5] += error[:,5:].detach().sum().item()/1376
                print(f'smoke complete: steps={step+1} loss={float(loss.detach()):.6g} tau={pq.temperature:.6g} '
                      f'rate_bits_per_token={totals[1]/n_tokens:.6g} '
                      f'postln_distortion_per_token={totals[0]/n_tokens:.6g} '
                      f'weighted_distortion_over_rate={args.lmbda*totals[0]/max(totals[1],1e-30):.6g}', flush=True)
                print('last_batch_distortion_per_token_by_type '
                      + json.dumps(dict(zip(['cls','reg1','reg2','reg3','reg4','patch'],
                                            (token_type_sse/len(ids)).tolist()))), flush=True)
                from examples.orfc_2446.ecvq_codec import ECVQOrthoRotationFeatureCodec
                codec.eval()
                smoke_path = out/'smoke.npz'
                export(codec,smoke_path,cfg,epoch+1)
                deployed = ECVQOrthoRotationFeatureCodec(str(smoke_path)).to(device).eval()
                with torch.no_grad():
                    x = raw[:1]
                    expected, _ = reconstruct(x,codec)
                    actual = deployed.decompress(**deployed.compress(x))['h_hat']
                    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=0.05)
                print('smoke exported real-rANS round trip matches trained codec',flush=True)
                return
        sched.step()
        codec.eval()
        val_sse, val_count, val_rate = 0., 0, 0.
        with torch.no_grad():
            for pos in range(n_train, len(names), args.batch_size):
                ids = list(range(pos, min(len(names),pos+args.batch_size)))
                raw, target = load_batch(ids,names,feat_root,teacher,device)
                decoded, _ = reconstruct(raw,codec)
                err = (tail(decoded)[:,5:].float()-target[:,5:]).square()
                val_sse += err.sum().item(); val_count += err.numel()
                val_rate += pq._last_rate.item()*len(ids)
        score = val_sse/val_count
        is_best = score < best
        best = min(best,score)
        row={'epoch':epoch+1,'seconds':time.time()-began,'tau':pq.temperature,
             'train_distortion_per_token':totals[0]/(n_train*1381),
             'train_rate_bits_per_token':totals[1]/(n_train*1381),
             'train_weighted_distortion_over_rate':args.lmbda*totals[0]/max(totals[1],1e-30),
             'val_patch_postln_mse':score,'val_rate_bits_per_token':val_rate/len(split['validation'])}
        print(json.dumps(row,sort_keys=True),flush=True)
        with (out/'history.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
        payload={'epoch':epoch+1,'best':best,'codec':codec.state_dict(),'optimizer':optim.state_dict(),
                 'scheduler':sched.state_dict(),'config':cfg}
        tmp=out/'.last.tmp'; torch.save(payload,tmp); os.replace(tmp,last)
        if is_best:
            tmp=out/'.best.tmp'; torch.save(payload,tmp); os.replace(tmp,out/'best.pt')
            tmp=out/'.best.tmp.npz'; export(codec,tmp,cfg,epoch+1); os.replace(tmp,out/'best.npz')


if __name__ == '__main__':
    main()
