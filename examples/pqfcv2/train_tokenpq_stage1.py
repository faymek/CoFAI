#!/usr/bin/env python3
"""Train token-axis codebooks and grouped PMFs without any rotation."""
import argparse, json, random, sys, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from examples.pqfcv2.tokenpq_model import TokenPQ,file_sha256
from examples.pqfcv2.train_stage2 import load_entry
from examples.pqfcv2.train_tokenpq_stage2 import split_entries

def parse():
 p=argparse.ArgumentParser(description=__doc__)
 for x in ('rms-source','backbone','output-dir'):p.add_argument('--'+x,required=True)
 p.add_argument('--feature-index',action='append',required=True)
 p.add_argument('--ade-list',default=str(ROOT/'examples/vq_ufc/dinov3/data_lists/ade_1w.txt'));p.add_argument('--nyu-list',default=str(ROOT/'examples/vq_ufc/dinov3/data_lists/nyu_train_1w.txt'))
 p.add_argument('--K',type=int,default=2048);p.add_argument('--epochs',type=int,default=8);p.add_argument('--batch-size',type=int,default=4);p.add_argument('--lr',type=float,default=0.001);p.add_argument('--lmbda',type=float,default=100.0)
 p.add_argument('--temperature',type=float,default=.5);p.add_argument('--group-chunk',type=int,default=4);p.add_argument('--block-tokens',type=int,default=241);p.add_argument('--val-per-domain',type=int,default=200);p.add_argument('--split-seed',type=int,default=42);p.add_argument('--seed',type=int,default=42)
 p.add_argument('--resume',action='store_true');p.add_argument('--init-images',type=int,default=4);p.add_argument('--max-train',type=int,default=0);p.add_argument('--max-val-per-domain',type=int,default=0,help='smoke test only');p.add_argument('--device',default='cuda:0')
 return p.parse_args()

def main():
 a=parse()
 if a.K<2 or a.epochs<1 or a.init_images<1 or a.batch_size<1:raise ValueError('invalid configuration')
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);device=torch.device(a.device)
 train,vals,old=split_entries(a);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 if (out/'last.pt').exists() and not a.resume:raise ValueError('output exists; use --resume or a new directory')
 if a.resume and not (out/'last.pt').exists():raise ValueError('no last.pt to resume')
 split={'split_seed':a.split_seed,'train':train,'validation':vals,'original_validation':old};split_path=out/'split.json'
 if split_path.exists() and json.loads(split_path.read_text())!=json.loads(json.dumps(split)):raise ValueError('existing split differs')
 split_path.write_text(json.dumps(split,indent=2));split_sha=hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()
 if a.max_val_per_domain:vals={k:v[:a.max_val_per_domain] for k,v in vals.items()}
 with np.load(a.rms_source,allow_pickle=False) as f:
  prefix=np.array(f['prefix_position_channel_rms'] if 'prefix_position_channel_rms' in f else f['prefix_rms'])
  patch=np.array(f['patch_channel_rms'] if 'patch_channel_rms' in f else f['patch_rms'])
 if patch.shape!=(1024,) or prefix.shape!=(5,1024):raise ValueError('expected 5 prefix tokens and 1024 channels')
 g=128;codebooks=torch.zeros(g,a.K,8);pmf=torch.full((g,a.K),1/a.K)
 model=TokenPQ(codebooks,pmf,prefix,patch,a.block_tokens,trainable=True).to(device)
 with safe_open(a.backbone,framework='pt',device='cpu') as f:w=f.get_tensor('norm.weight').to(device);b=f.get_tensor('norm.bias').to(device)
 opt=torch.optim.AdamW(model.parameters(),lr=a.lr);best=float('inf');first_epoch=0
 rms_sha=file_sha256(a.rms_source);backbone_sha=file_sha256(a.backbone)
 if a.resume:
  c=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
  if c['split_sha256']!=split_sha or c['rms_source_sha256']!=rms_sha or c['backbone_sha256']!=backbone_sha:raise ValueError('resume inputs differ')
  for key in ('K','epochs','batch_size','lr','lmbda','temperature','group_chunk','block_tokens','val_per_domain','split_seed','seed','init_images','max_train','max_val_per_domain'):
   if c['args'][key]!=getattr(a,key):raise ValueError(f'resume mismatch: {key}')
  model.load_state_dict(c['model']);opt.load_state_dict(c['optimizer']);best=c['best'];first_epoch=c['epoch']
  if first_epoch>=a.epochs and (out/'tokenpq_stage1.npz').exists():
   print('training already complete; preserving existing stage1 artifact',flush=True);return
  torch.set_rng_state(c['torch_rng_state'])
  if device.type=='cuda' and c.get('cuda_rng_state') is not None:torch.cuda.set_rng_state(c['cuda_rng_state'],device)
 else:
  with torch.no_grad():
   samples=[]
   for entry in train[:a.init_images]:
    x=load_entry(entry,device);v,_=model.vectors(model.normalize(x),a.block_tokens);samples.append(v.cpu())
   pool=torch.cat(samples,1);gen=torch.Generator().manual_seed(a.seed)
   for i in range(g):
    idx=torch.randperm(pool.shape[1],generator=gen)[:a.K]
    if idx.numel()<a.K:idx=torch.cat((idx,torch.randint(pool.shape[1],(a.K-idx.numel(),),generator=gen)))
    model.codebooks[i].copy_(pool[i,idx].to(device))
 def loss(x,training):
  v,shape=model.vectors(model.normalize(x),a.block_tokens)
  if training:q,bits=model.soft(v,a.temperature,a.group_chunk);z=model.restore(q,shape)
  else:
   ids=model.labels(v,a.group_chunk);z=model.decode(ids,shape);bits=-torch.log2(torch.gather(model.pmf(),1,ids).clamp_min(1e-12)).sum()
  y=model.denormalize(z);err=(F.layer_norm(x,(1024,),w,b,1e-6)-F.layer_norm(y,(1024,),w,b,1e-6)).square().sum()
  total=bits+a.lmbda*err
  if not torch.isfinite(total):raise FloatingPointError('non-finite loss')
  return total,bits,err
 for epoch in range(first_epoch,a.epochs):
  model.train();order=train.copy();random.Random(a.seed+epoch).shuffle(order);opt.zero_grad(set_to_none=True);total=0
  for i,e in enumerate(tqdm(order,desc=f'train stage1 {epoch+1}')):
   x=load_entry(e,device);l,_,_=loss(x,True);count=min(a.batch_size,len(order)-(i//a.batch_size)*a.batch_size);(l/count).backward();total+=l.detach().item()
   if (i+1)%a.batch_size==0 or i+1==len(order):torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
  model.eval();validation={}
  with torch.no_grad():
   for domain,entries in vals.items():
    accum=np.zeros(3)
    for e in tqdm(entries,desc=f'val {domain}'):accum += [float(t.item()) for t in loss(load_entry(e,device),False)]
    validation[domain]=(accum/len(entries)).tolist()
  score=sum(validation[d][0]*len(vals[d]) for d in vals)/sum(len(v) for v in vals.values());improved=score<best;best=min(score,best)
  ck={'epoch':epoch+1,'model':model.state_dict(),'optimizer':opt.state_dict(),'best':best,'args':vars(a),'split_sha256':split_sha,'rms_source_sha256':rms_sha,'backbone_sha256':backbone_sha,'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state(device) if device.type=='cuda' else None}
  torch.save(ck,out/'last.pt')
  if improved:torch.save(ck,out/'best.pt')
  row={'epoch':epoch+1,'train_loss_per_image':total/len(order),'validation':validation,'val_loss_per_image':score,'best_val_loss':best};print(json.dumps(row),flush=True)
  with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
 ck=torch.load(out/'best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['model']);model.eval()
 np.savez_compressed(out/'tokenpq_stage1.npz',tokenpq_version=np.int64(1),codebooks=model.codebooks.detach().cpu().numpy(),pmf=model.pmf().detach().cpu().numpy(),prefix_rms=prefix,patch_rms=patch,block_tokens=np.int64(a.block_tokens),split_sha256=np.array(split_sha),backbone_sha256=np.array(ck['backbone_sha256']))
 print(f'exported stage1 best epoch={ck["epoch"]} -> {out/"tokenpq_stage1.npz"}',flush=True)
if __name__=='__main__':main()
