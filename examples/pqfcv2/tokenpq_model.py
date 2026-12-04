"""Token-axis PQ: one token-vector codebook shared by each 8-channel group."""
import hashlib, math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from cofai.entropy_models.static_categorical import StaticCategoricalEntropyModel
from cofai.entropy_models.vq_ufc_model import SequenceAnalysisTransform,SequenceSynthesisTransform
from cofai.ops.orfc import batched_assign


def file_sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()


class TokenPQ(nn.Module):
 """[B,L,C] into groups G=C/8 of token vectors of length d=8.
 Each channel uses its group's shared codebook. Tokens never cross block edges.
 """
 def __init__(self,codebooks,pmf,prefix_rms,patch_rms,block_tokens=241,trainable=False):
  super().__init__();codebooks=torch.as_tensor(codebooks,dtype=torch.float32);pmf=torch.as_tensor(pmf,dtype=torch.float32)
  self.G,self.K,self.dim=codebooks.shape;self.channels=self.G*8;self.block_tokens=int(block_tokens)
  if self.dim!=8 or self.block_tokens<1 or pmf.shape!=(self.G,self.K):raise ValueError('invalid codebook shape')
  if trainable:
   self.codebooks=nn.Parameter(codebooks.clone());self.logits=nn.Parameter(pmf.clamp_min(1e-12).log())
  else:
   self.register_buffer('codebooks',codebooks.clone());self.register_buffer('fixed_pmf',pmf/pmf.sum(-1,keepdim=True))
   self.entropy=StaticCategoricalEntropyModel(self.fixed_pmf)
  self.register_buffer('prefix_rms',torch.as_tensor(prefix_rms,dtype=torch.float32).clone());self.register_buffer('patch_rms',torch.as_tensor(patch_rms,dtype=torch.float32).clone())
  self.n_prefix=self.prefix_rms.shape[0]
  if self.prefix_rms.shape!=(5,self.channels) or self.patch_rms.shape!=(self.channels,) or (self.prefix_rms<=0).any() or (self.patch_rms<=0).any():raise ValueError('invalid prefix/patch RMS')
  if not all(torch.isfinite(v).all() for v in (self.codebooks,pmf,self.prefix_rms,self.patch_rms)):raise ValueError('nonfinite parameters')
 def pmf(self):return torch.softmax(self.logits,-1) if hasattr(self,'logits') else self.fixed_pmf
 def normalize(self,x):
  if x.ndim!=3 or x.shape[-1]!=self.channels or x.shape[1]<=5:raise ValueError('bad feature shape')
  return torch.cat([x[:,:5].float()/self.prefix_rms,x[:,5:].float()/self.patch_rms],1)
 def denormalize(self,x):return torch.cat([x[:,:5]*self.prefix_rms,x[:,5:]*self.patch_rms],1)
 def vectors(self,x,segment):
  b,l,c=x.shape; blocks=math.ceil(l/segment);padded=F.pad(x,(0,0,0,blocks*segment-l)); padded=padded.reshape(b,blocks,segment,self.G,8)
  padded=padded.permute(3,0,1,4,2); padded=F.pad(padded,(0,(-segment)%self.dim))
  return padded.reshape(self.G,-1,self.dim),(b,l,blocks,segment)
 def restore(self,v,shape):
  b,l,blocks,segment=shape;chunks=math.ceil(segment/self.dim)
  x=v.reshape(self.G,b,blocks,8,chunks*self.dim)[...,:segment]
  return x.permute(1,2,4,0,3).reshape(b,blocks*segment,self.channels)[:,:l].contiguous()
 def labels(self,v,group_chunk=4):
  return torch.cat([batched_assign(v[i:i+group_chunk].contiguous(),self.codebooks[i:i+group_chunk],device=v.device)[1] for i in range(0,self.G,group_chunk)],0)
 def decode(self,labels,shape):
  q=torch.gather(self.codebooks,1,labels.unsqueeze(-1).expand(-1,-1,self.dim));return self.restore(q,shape)
 def soft(self,v,temp=0.5,group_chunk=4):
  if temp<=0 or group_chunk<1:raise ValueError('invalid temp/group_chunk')
  outputs=[];rates=[];logp=-torch.log2(self.pmf().clamp_min(1e-12))
  def quant(x,cb,cost):
   dist=(x.square().sum(-1,keepdim=True)+cb.square().sum(-1).unsqueeze(1)-2*torch.bmm(x,cb.transpose(1,2))).clamp_min(0)
   ids=dist.argmin(-1);s=torch.softmax(-dist/temp,-1);weights=F.one_hot(ids,self.K).to(s.dtype)-s.detach()+s
   return torch.bmm(weights,cb),(weights*cost.unsqueeze(1)).sum()
  for i in range(0,self.G,group_chunk):
   q,r=checkpoint(quant,v[i:i+group_chunk],self.codebooks[i:i+group_chunk],logp[i:i+group_chunk],use_reentrant=False);outputs.append(q);rates.append(r)
  return torch.cat(outputs,0),torch.stack(rates).sum()
 @classmethod
 def from_npz(cls,path):
  with np.load(path,allow_pickle=False) as f:
   if int(f['tokenpq_version'])!=1:raise ValueError('invalid token-PQ artifact')
   return cls(f['codebooks'],f['pmf'],f['prefix_rms'],f['patch_rms'],int(f['block_tokens']))


class Stage2Model(nn.Module):
 def __init__(self,stage1_path,block_tokens=241,latent_tokens=72):
  super().__init__();self.pq=TokenPQ.from_npz(stage1_path)
  if block_tokens!=self.pq.block_tokens or not 0<latent_tokens<=block_tokens:raise ValueError('stage1/block/latent mismatch')
  self.block_tokens=block_tokens;self.latent_tokens=latent_tokens;self.channels=self.pq.channels
  self.analysis=SequenceAnalysisTransform(block_tokens,latent_tokens);self.synthesis=SequenceSynthesisTransform(latent_tokens,block_tokens)
 def train_forward(self,h,temperature=0.5,group_chunk=4):
  y=self.analysis(self.pq.normalize(h));v,shape=self.pq.vectors(y,self.latent_tokens);q,bits=self.pq.soft(v,temperature,group_chunk);z=self.pq.restore(q,shape)
  return self.pq.denormalize(self.synthesis(z,h.shape[1])),bits
 def forward(self,h,token_res=None,qp=0,**kwargs):
  y=self.analysis(self.pq.normalize(h));v,shape=self.pq.vectors(y,self.latent_tokens);labels=self.pq.labels(v);q=self.pq.decode(labels,shape)
  return {'h_hat':self.pq.denormalize(self.synthesis(q,h.shape[1])),'likelihoods':{'pq':self.pq.entropy(labels)}}
 def compress(self,h,token_res=None,qp=0,**kwargs):
  y=self.analysis(self.pq.normalize(h));v,shape=self.pq.vectors(y,self.latent_tokens);ids=self.pq.labels(v)
  return {'strings':{'pq':[[s] for s in self.pq.entropy.compress(ids)]},'pstate':{'shape':tuple(h.shape),'latent_length':y.shape[1],'symbols_per_group':ids.shape[1]}}
 def decompress(self,strings,pstate,**kwargs):
  b,l,c=map(int,pstate['shape']);n=int(pstate['latent_length']);blocks=math.ceil(l/self.block_tokens)
  if c!=self.channels or n!=blocks*self.latent_tokens:raise ValueError('invalid stream shape')
  ns=b*blocks*8*math.ceil(self.latent_tokens/self.pq.dim)
  if int(pstate['symbols_per_group'])!=ns:raise ValueError('invalid symbol count')
  ids=self.pq.entropy.decompress([s[0] for s in strings['pq']],num_samples=ns)
  q=self.pq.decode(ids,(b,n,blocks,self.latent_tokens))
  return {'h_hat':self.pq.denormalize(self.synthesis(q,l))}


class TokenPQStage2Codec(Stage2Model):
 def __init__(self,stage1_path,checkpoint_path):
  c=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
  if c['stage1_sha256']!=file_sha256(stage1_path):raise ValueError('stage1 artifact mismatch')
  super().__init__(stage1_path,c['block_tokens'],c['latent_tokens']);self.analysis.load_state_dict(c['analysis']);self.synthesis.load_state_dict(c['synthesis'])


class TokenPQStage1Codec(nn.Module):
 """Real-bitstream evaluation of frozen token-PQ without adapters."""
 def __init__(self,stage1_path):
  super().__init__();self.pq=TokenPQ.from_npz(stage1_path)
 def forward(self,h,token_res=None,qp=0,**kwargs):
  v,shape=self.pq.vectors(self.pq.normalize(h),self.pq.block_tokens);ids=self.pq.labels(v)
  return {'h_hat':self.pq.denormalize(self.pq.decode(ids,shape)),'likelihoods':{'pq':self.pq.entropy(ids)}}
 def compress(self,h,token_res=None,qp=0,**kwargs):
  v,shape=self.pq.vectors(self.pq.normalize(h),self.pq.block_tokens);ids=self.pq.labels(v)
  return {'strings':{'pq':[[s] for s in self.pq.entropy.compress(ids)]},'pstate':{'shape':tuple(h.shape),'symbols_per_group':ids.shape[1]}}
 def decompress(self,strings,pstate,**kwargs):
  b,l,c=map(int,pstate['shape']);blocks=math.ceil(l/self.pq.block_tokens)
  ns=b*blocks*8*math.ceil(self.pq.block_tokens/self.pq.dim)
  if c!=self.pq.channels or int(pstate['symbols_per_group'])!=ns:raise ValueError('invalid stream shape')
  ids=self.pq.entropy.decompress([s[0] for s in strings['pq']],num_samples=ns)
  return {'h_hat':self.pq.denormalize(self.pq.decode(ids,(b,l,blocks,self.pq.block_tokens)))}
