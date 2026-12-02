from __future__ import annotations

import copy
import torch
from torch import nn
from torch.nn import functional as F

from models.phase_prediction import phase_plan,gather


class QueryPredictor(nn.Module):
    def __init__(self,dim=192,heads=4,conditioned=False):
        super().__init__()
        self.query=nn.Sequential(nn.Linear(5,dim),nn.LayerNorm(dim),nn.GELU())
        self.qnorm=nn.LayerNorm(dim);self.knorm=nn.LayerNorm(dim)
        self.attn=nn.MultiheadAttention(dim,heads,batch_first=True,dropout=0.)
        self.ffn=nn.Sequential(nn.LayerNorm(dim),nn.Linear(dim,dim*2),nn.GELU(),nn.Linear(dim*2,dim))
        self.out=nn.Linear(dim,dim)
        self.baseline_projection=nn.Linear(dim,dim,bias=False) if conditioned else None
    def forward(self,coordinates,keys,valid,query_valid,baseline=None):
        q=self.qnorm(self.query(coordinates.float())).to(keys.dtype)
        if baseline is not None:
            q=q+self.baseline_projection(baseline.detach().to(q.dtype))
        k=self.knorm(keys)
        h,_=self.attn(q,k,k,key_padding_mask=~valid,need_weights=False)
        h=q+h;h=h+self.ffn(h)
        return self.out(h).masked_fill(~query_valid[...,None],0.)


def query_loss(pred,target,valid):
    values=F.smooth_l1_loss(pred.float(),target.detach().float(),reduction='none').mean(-1)
    return ((values*valid).sum(1)/valid.sum(1).clamp_min(1)).mean()


@torch.no_grad()
def visible_record_tokens(encoder,x,visible):
    """Frozen auxiliary masked path; official Global pretraining forward stays unchanged."""
    patches=encoder.patch_embed(x)
    b,n,d=patches.shape
    patches=patches+encoder.pos_embed[:,:n].to(patches.dtype)
    registers=encoder.registers.to(patches.dtype).expand(b,-1,-1)
    patches=torch.cat((registers,patches),1)
    keep=torch.cat((torch.ones(b,registers.shape[1],dtype=torch.bool,device=x.device),visible),1)
    for block in encoder.blocks:
        h=block.norm1(patches);attention=block.attn
        qkv=attention.qkv(h).reshape(b,h.shape[1],3,attention.num_heads,d//attention.num_heads).permute(2,0,3,1,4)
        h=F.scaled_dot_product_attention(qkv[0],qkv[1],qkv[2],attn_mask=keep[:,None,None,:],dropout_p=0.)
        h=h.transpose(1,2).reshape(b,-1,d)
        h=attention.proj_dropout(attention.proj(h))
        patches=patches+block.attn_ls(h)
        patches=patches+block.mlp_ls(block.mlp(block.norm2(patches)))
    patches=encoder.norm(patches)[:,registers.shape[1]:]
    return patches.masked_fill(~visible[...,None],0.)


class ContextFit(nn.Module):
    def __init__(self,global_encoder,reference,seed=0,guard=20,phases=((-125,-40),(-40,50),(50,225))):
        super().__init__()
        self.anchor=global_encoder.requires_grad_(False).eval()
        self.reference=reference.requires_grad_(False).eval()
        self.pg=QueryPredictor(reference.config.local_dim,reference.config.intra_heads)
        self.seed=seed
        self.guard=guard
        self.phases=phases
    def train(self,mode=True):
        super().train(mode);self.anchor.eval();self.reference.eval();return self
    def forward(self,gx,bx,peaks,valid,keys):
        plan=phase_plan(peaks,valid,keys,self.seed,self.guard,self.phases)
        with torch.no_grad():
            context=visible_record_tokens(self.anchor,gx.masked_fill(plan.hidden[:,None,:],0.),plan.global_visible)
            target=gather(self.reference(bx,peaks,valid)['local'],plan)
        prediction=self.pg(plan.coordinates,context,plan.global_visible,plan.query_valid)
        return query_loss(prediction,target,plan.query_valid)


class ConditionedJEPA(nn.Module):
    def __init__(self,beat,global_encoder,reference,pg,seed=0,guard=20,phases=((-125,-40),(-40,50),(50,225))):
        super().__init__()
        self.beat=beat
        self.anchor=global_encoder.requires_grad_(False).eval()
        self.reference=reference.requires_grad_(False).eval()
        self.pg=pg.requires_grad_(False).eval()
        self.correction=QueryPredictor(beat.config.local_dim,beat.config.intra_heads,conditioned=True)
        self.seed=seed
        self.guard=guard
        self.phases=phases
    def train(self,mode=True):
        super().train(mode)
        self.anchor.eval();self.reference.eval();self.pg.eval();self.beat.target.eval()
        return self
    def forward(self,bx,peaks,valid,mask,gx,keys):
        result=self.beat(bx,peaks,valid,mask)
        plan=phase_plan(peaks,valid,keys,self.seed,self.guard,self.phases)
        online=self.beat.online(bx.masked_fill(plan.hidden[:,None,:],0.),peaks,valid,visible=plan.beat_visible)['local']
        with torch.no_grad():
            target=gather(self.reference(bx,peaks,valid)['local'],plan)
            context=visible_record_tokens(self.anchor,gx.masked_fill(plan.hidden[:,None,:],0.),plan.global_visible)
            baseline=self.pg(plan.coordinates,context,plan.global_visible,plan.query_valid)
        delta=self.correction(plan.coordinates,online.flatten(1,2),plan.beat_visible.flatten(1),plan.query_valid,baseline)
        result['aux_mean']=query_loss(baseline.detach()+delta,target,plan.query_valid)
        return result
