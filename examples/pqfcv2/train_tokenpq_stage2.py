#!/usr/bin/env python3
"""Token-axis PQ stage 2; frozen stage 1, train only token adapters."""
import argparse, json, math, random, sys, time, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tqdm import tqdm
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT))
from examples.pqfcv2.tokenpq_model import Stage2Model,file_sha256
from examples.pqfcv2.train_stage2 import load_entries,load_entry
from examples.pqfcv2.lists import read_ade_names,read_nyu_relpaths,ade_feature_name,nyu_feature_name


def parser():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage1',required=True);p.add_argument('--backbone',required=True);p.add_argument('--feature-index',action='append',required=True);p.add_argument('--output-dir',required=True)
 p.add_argument('--ade-list',default=str(ROOT/'examples/vq_ufc/dinov3/data_lists/ade_1w.txt'));p.add_argument('--nyu-list',default=str(ROOT/'examples/vq_ufc/dinov3/data_lists/nyu_train_1w.txt'))
 p.add_argument('--latent-tokens',required=True,type=int);p.add_argument('--block-tokens',type=int,default=241);p.add_argument('--epochs',type=int,default=8);p.add_argument('--batch-size',type=int,default=4)
 p.add_argument('--lr',type=float,default=0.001);p.add_argument('--lmbda',type=float,default=100.0);p.add_argument('--temperature-start',type=float,default=.5);p.add_argument('--temperature-end',type=float,default=.5)
 p.add_argument('--group-chunk',type=int,default=8);p.add_argument('--val-per-domain',type=int,default=200);p.add_argument('--split-seed',type=int,default=42);p.add_argument('--seed',type=int,default=42)
 p.add_argument('--allow-split-mismatch',action='store_true',help='allow a stage-1 split hash mismatch after independently verifying the feature split');p.add_argument('--max-val-per-domain',type=int,default=0,help='smoke-test only');p.add_argument('--max-train',type=int,default=0,help='smoke-test only');p.add_argument('--device',default='cuda:0');p.add_argument('--resume',action='store_true')
 return p

def dom(entry):
 name=Path(entry[0]).parent.name
 if name not in ('ade_1w','nyu_1w'): raise ValueError(f'unknown feature domain {name}')
 return 'ade' if name=='ade_1w' else 'nyu'

def split_entries(a):
 entries=load_entries(a.feature_index); by_name={e[1]:e for e in entries}
 names=[ade_feature_name(x) for x in read_ade_names(Path(a.ade_list))]+[Path(nyu_feature_name(x)).stem+'.npy' for x in read_nyu_relpaths(Path(a.nyu_list))]
 if len(by_name)!=len(entries) or set(names)!=set(by_name): raise ValueError('feature archives do not match original training lists')
 entries=[by_name[n] for n in names]; order=np.random.RandomState(a.split_seed).permutation(len(entries)); shuffled=[entries[i] for i in order]
 old=shuffled[:50]; selected={'nyu':[],'ade':[]}
 for e in old: selected[dom(e)].append(e)
 if any(len(v)>a.val_per_domain for v in selected.values()): raise ValueError('val-per-domain too small to preserve original validation')
 train=[]
 for e in shuffled[50:]:
  d=dom(e)
  if len(selected[d])<a.val_per_domain:selected[d].append(e)
  else:train.append(e)
 if any(len(v)!=a.val_per_domain for v in selected.values()): raise ValueError('not enough validation features')
 if a.max_train:train=train[:a.max_train]
 return train,selected,old

def temperature(epoch,a):
 if a.temperature_start<=0 or a.temperature_end<=0 or a.epochs<1: raise ValueError('positive temperatures and epochs required')
 return a.temperature_start*(a.temperature_end/a.temperature_start)**(epoch/max(a.epochs-1,1))

def main():
 a=parser().parse_args();temperature(0,a)
 if a.batch_size<1 or a.lr<=0:raise ValueError('invalid batch size or learning rate')
 random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);device=torch.device(a.device)
 train,vals,old=split_entries(a);out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
 split={'split_seed':a.split_seed,'train':train,'validation':vals,'original_validation':old};path=out/'split.json'
 if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(split)):raise ValueError('existing split differs; use a new output directory')
 if (out/'last.pt').exists() and not a.resume: raise ValueError('output exists; use --resume or a new output directory')
 path.write_text(json.dumps(split,indent=2));
 with np.load(a.stage1,allow_pickle=False) as f:
  saved_split=str(f['split_sha256']); saved_backbone=str(f['backbone_sha256'])
 if hashlib.sha256(json.dumps(split,sort_keys=True).encode()).hexdigest()!=saved_split:
  if not a.allow_split_mismatch:raise ValueError('stage1 split hash differs; paths may have changed. Verify the split, then pass --allow-split-mismatch if appropriate')
  print('WARNING: stage1 split hash mismatch; split equivalence was not verified',flush=True)
 if file_sha256(a.backbone)!=saved_backbone:raise ValueError('stage1 and stage2 backbone differ')
 if a.max_val_per_domain:vals={d:es[:a.max_val_per_domain] for d,es in vals.items()}
 model=Stage2Model(a.stage1,a.block_tokens,a.latent_tokens).to(device)
 with safe_open(a.backbone,framework='pt',device='cpu') as f:weight,bias=f.get_tensor('norm.weight').to(device),f.get_tensor('norm.bias').to(device)
 params=list(model.analysis.parameters())+list(model.synthesis.parameters());opt=torch.optim.AdamW(params,lr=a.lr)
 sha=file_sha256(a.stage1);bsha=file_sha256(a.backbone);first,best=0,float('inf')
 if a.resume:
  c=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
  if c['stage1_sha256']!=sha or c['backbone_sha256']!=bsha:raise ValueError('resume weights mismatch')
  keys=('latent_tokens','block_tokens','epochs','batch_size','lr','lmbda','temperature_start','temperature_end','group_chunk','val_per_domain','split_seed','seed','max_train','max_val_per_domain')
  for k in keys:
   if c['args'][k]!=getattr(a,k):raise ValueError(f'resume mismatch: {k}')
  model.analysis.load_state_dict(c['analysis']);model.synthesis.load_state_dict(c['synthesis']);opt.load_state_dict(c['optimizer']);first,best=c['epoch'],c['best']
  torch.set_rng_state(c['torch_rng_state']);
  if device.type=='cuda' and c.get('cuda_rng_state') is not None:torch.cuda.set_rng_state(c['cuda_rng_state'],device)
 def loss(x,training,temp):
  if training:y,bits=model.train_forward(x,temp,a.group_chunk)
  else:
   v=model(x);y=v['h_hat'];bits=-torch.log2(v['likelihoods']['pq'].clamp_min(1e-12)).sum()
  teacher=F.layer_norm(x,(model.channels,),weight,bias,1e-6);student=F.layer_norm(y,(model.channels,),weight,bias,1e-6)
  err=(teacher-student).square().sum();loss=bits+a.lmbda*err
  if not torch.isfinite(loss):raise FloatingPointError('non-finite loss')
  return loss,bits,err
 oldids={(e[0],e[1]) for e in old}
 print(f'train={len(train)} val_nyu={len(vals["nyu"])} val_ade={len(vals["ade"])} original_val={len(old)}',flush=True)
 for ep in range(first,a.epochs):
  temp=temperature(ep,a);model.train();order=train.copy();random.Random(a.seed+ep).shuffle(order);tot=np.zeros(3);opt.zero_grad(set_to_none=True);grad_sum=0.;grad_max=0.;clip_count=0;steps=0
  for i,e in enumerate(tqdm(order,desc=f'train epoch={ep+1} temp={temp:.4f}')):
   x=load_entry(e,device);v=loss(x,True,temp);count=min(a.batch_size,len(order)-(i//a.batch_size)*a.batch_size);(v[0]/count).backward();tot += [x.detach().item() for x in v]
   if (i+1)%a.batch_size==0 or i+1==len(order):
    norm=torch.nn.utils.clip_grad_norm_(params,1.0,error_if_nonfinite=True).item();grad_sum+=norm;grad_max=max(grad_max,norm);clip_count+=int(norm>1);steps+=1;opt.step();opt.zero_grad(set_to_none=True)
  model.eval();vm={d:{'images':0,'sum_loss':0.,'sum_bits':0.,'sum_distortion':0.,'elements':0,'original_images':0,'original_loss':0.} for d in vals}
  with torch.no_grad():
   for d,es in vals.items():
    for e in tqdm(es,desc=f'validate {d}'):
     x=load_entry(e,device);v=loss(x,False,temp);m=vm[d];m['images']+=1;m['sum_loss']+=v[0].item();m['sum_bits']+=v[1].item();m['sum_distortion']+=v[2].item();m['elements']+=x.numel()
     if (e[0],e[1]) in oldids:m['original_images']+=1;m['original_loss']+=v[0].item()
  for m in vm.values():
   m['loss_per_image']=m['sum_loss']/m['images'];m['bits_per_image']=m['sum_bits']/m['images'];m['postln_mse_per_element']=m['sum_distortion']/m['elements'];m['original_loss_per_image']=m['original_loss']/m['original_images'] if m['original_images'] else None
  mean_val=sum(m['sum_loss'] for m in vm.values())/sum(m['images'] for m in vm.values());better=mean_val<best;best=min(best,mean_val)
  ck={'version':1,'study_format':1,'epoch':ep+1,'stage1_sha256':sha,'backbone_sha256':bsha,'block_tokens':a.block_tokens,'latent_tokens':a.latent_tokens,'analysis':model.analysis.state_dict(),'synthesis':model.synthesis.state_dict(),'optimizer':opt.state_dict(),'best':best,'args':vars(a),'torch_rng_state':torch.get_rng_state(),'cuda_rng_state':torch.cuda.get_rng_state(device) if device.type=='cuda' else None}
  torch.save(ck,out/f'epoch_{ep+1:02d}.pt');torch.save(ck,out/'last.pt')
  if better:torch.save(ck,out/'best.pt')
  row={'epoch':ep+1,'temperature':temp,'learning_rate':opt.param_groups[0]['lr'],'train_loss_bits_distortion_per_image':(tot/max(len(order),1)).tolist(),'val':vm,'val_loss_per_image':mean_val,'best_val_loss':best,'grad_norm_mean':grad_sum/max(steps,1),'grad_norm_max':grad_max,'clipped_steps':clip_count,'optimizer_steps':steps}
  with (out/'history.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  print(json.dumps(row),flush=True)
if __name__=='__main__':main()
