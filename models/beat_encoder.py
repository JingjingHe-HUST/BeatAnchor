from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class BeatConfig:
    local_dim: int = 192
    intra_depth: int = 8
    intra_heads: int = 4
    pred_dim: int = 96
    predictor_depth: int = 8
    predictor_heads: int = 4
    mlp_ratio: float = 4.
    norm_eps: float = 1e-6
    local_stride: int = 5
    roi_tokens: int = 40
    roi_pre_sec: float = .25
    roi_post_sec: float = .45
    num_channels: int = 12
    dropout: float = 0.

    @classmethod
    def from_spec(cls, spec):
        return cls(local_dim=spec['dim'],intra_depth=spec['depth'],intra_heads=spec['heads'],
                   pred_dim=spec['pred_dim'],predictor_depth=spec['pred_depth'],predictor_heads=spec['pred_heads'],
                   mlp_ratio=spec['mlp_ratio'],norm_eps=spec['norm_eps'],local_stride=spec['stride'],roi_tokens=spec['roi_tokens'])


class LocalFeatureStem(nn.Module):
    def __init__(self, config: BeatConfig):
        super().__init__()
        hidden=config.local_dim//2
        group=lambda d:next(g for g in range(min(d,8),0,-1) if d%g==0)
        self.net=nn.Sequential(
            nn.Conv1d(config.num_channels,hidden,kernel_size=15,stride=config.local_stride,padding=7),
            nn.GroupNorm(group(hidden),hidden),nn.GELU(),
            nn.Conv1d(hidden,config.local_dim,kernel_size=5,stride=1,padding=2),
            nn.GroupNorm(group(config.local_dim),config.local_dim),nn.GELU())
    def forward(self,x):
        return self.net(x).transpose(1,2)


def roi_align(feature_map,peaks,stride: int,tokens: int=40):
    # Coordinates/interpolation stay FP32 under BF16, preserving the raw-sample guard geometry.
    fmap=feature_map.float()
    start,end=(peaks.float()-125)/stride,(peaks.float()+225)/stride
    fraction=(torch.arange(tokens,device=peaks.device,dtype=torch.float32)+.5)/tokens
    position=(start[...,None]+fraction*(end-start)[...,None]-.5).clamp(0,fmap.shape[1]-1)
    left=position.floor().long();right=(left+1).clamp(max=fmap.shape[1]-1)
    rows=torch.arange(len(fmap),device=fmap.device)[:,None,None]
    alpha=(position-left).unsqueeze(-1)
    return fmap[rows,left]+alpha*(fmap[rows,right]-fmap[rows,left])


class IntraBeatTokenEncoder(nn.Module):
    def __init__(self, config: BeatConfig):
        super().__init__()
        self.mask_token=nn.Parameter(torch.zeros(1,1,1,config.local_dim))
        self.local_position_embedding=nn.Parameter(torch.zeros(1,1,config.roi_tokens,config.local_dim))
        self.input_norm=nn.LayerNorm(config.local_dim,eps=config.norm_eps)
        self.relative_position_embedding=nn.Sequential(nn.Linear(1,config.local_dim),nn.GELU(),nn.Linear(config.local_dim,config.local_dim))
        block=nn.TransformerEncoderLayer(d_model=config.local_dim,nhead=config.intra_heads,
              dim_feedforward=int(config.local_dim*config.mlp_ratio),dropout=0.,
              activation='gelu',batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(block,num_layers=config.intra_depth)
        self.norm=nn.LayerNorm(config.local_dim,eps=config.norm_eps)
        nn.init.normal_(self.mask_token,std=.02)
        nn.init.normal_(self.local_position_embedding,std=.02)
    def forward(self,roi,relative,token_mask=None,visible=None):
        if token_mask is not None:
            roi=torch.where(token_mask[...,None],self.mask_token.to(roi.dtype),roi)
        roi=roi+self.local_position_embedding.to(roi.dtype)+self.relative_position_embedding(relative.to(roi.dtype))
        b,n,k,d=roi.shape
        encoded=self.input_norm(roi).reshape(b*n,k,d)
        padding=None
        if visible is not None:
            safe=visible.reshape(b*n,k).clone()
            safe[~safe.any(1),0]=True
            padding=~safe
        encoded=self.transformer(encoded,src_key_padding_mask=padding)
        if padding is not None:
            encoded=encoded.masked_fill(padding[...,None],0.)
        encoded=self.norm(encoded).reshape(b,n,k,d)
        summary=encoded.mean(dim=2)
        return encoded,summary


class BeatEncoder(nn.Module):
    def __init__(self, config: BeatConfig):
        super().__init__()
        self.config=config
        self.local_stem=LocalFeatureStem(config)
        self.intra=IntraBeatTokenEncoder(config)
    def forward(self,x,peaks,valid,token_mask=None,visible=None):
        roi=roi_align(self.local_stem(x),peaks,self.config.local_stride,self.config.roi_tokens)
        relative=(-125+(torch.arange(self.config.roi_tokens,device=x.device,dtype=torch.float32)+.5)*350/self.config.roi_tokens)/500
        relative=relative.view(1,1,-1,1).expand(len(x),peaks.shape[1],-1,-1)
        if visible is not None:
            visible=visible|(~valid[...,None])
        local,summary=self.intra(roi,relative,token_mask,visible)
        return dict(local=local,summary=summary.masked_fill(~valid[...,None],0.))
    def representation(self,x,peaks,valid):
        summary=self(x,peaks,valid)['summary']
        return summary.masked_fill(~valid[...,None],0.).sum(1)/valid.sum(1,keepdim=True).clamp_min(1)


class BeatPredictor(nn.Module):
    def __init__(self, config: BeatConfig):
        super().__init__()
        self.input_proj=nn.Linear(config.local_dim,config.pred_dim)
        self.position_embedding=nn.Parameter(torch.zeros(1,1,config.roi_tokens,config.pred_dim))
        positions=torch.linspace(-.25,.45,config.roi_tokens)/.7
        self.register_buffer('relative_positions',positions.view(1,config.roi_tokens,1),persistent=False)
        self.relative_position_mlp=nn.Sequential(nn.Linear(1,config.pred_dim),nn.GELU(),nn.Linear(config.pred_dim,config.pred_dim))
        block=nn.TransformerEncoderLayer(d_model=config.pred_dim,nhead=config.predictor_heads,
               dim_feedforward=int(config.pred_dim*config.mlp_ratio),dropout=0.,activation='gelu',batch_first=True,norm_first=True)
        self.transformer=nn.TransformerEncoder(block,num_layers=config.predictor_depth)
        self.norm=nn.LayerNorm(config.pred_dim,eps=config.norm_eps)
        self.output_proj=nn.Linear(config.pred_dim,config.local_dim)
        nn.init.normal_(self.position_embedding,std=.02)
    def forward(self,local):
        b,n,k,_=local.shape
        relative=self.relative_position_mlp(self.relative_positions.to(local.dtype))
        x=self.input_proj(local)+self.position_embedding.to(local.dtype)+relative.unsqueeze(0)
        x=self.norm(self.transformer(x.reshape(b*n,k,-1)))
        return self.output_proj(x).reshape(b,n,k,-1)


class BeatJEPA(nn.Module):
    def __init__(self,config: BeatConfig):
        super().__init__()
        self.config=config
        self.online=BeatEncoder(config)
        self.target=copy.deepcopy(self.online).requires_grad_(False).eval()
        self.predictor=BeatPredictor(config)
    def train(self,mode=True):
        super().train(mode);self.target.eval();return self
    def forward(self,x,peaks,valid,mask):
        online=self.online(x,peaks,valid,token_mask=mask)['local']
        with torch.no_grad():
            target=self.target(x,peaks,valid)['local']
        pred=self.predictor(online)
        values=F.smooth_l1_loss(pred.float(),target.float(),reduction='none').mean(-1)
        mask=mask&valid[...,None]
        return dict(base_sum=(values*mask).sum(),base_count=mask.sum(),
                    aux_mean=values.sum()*0.)
    @torch.no_grad()
    def update_ema(self,momentum):
        for target,online in zip(self.target.parameters(),self.online.parameters()):
            target.mul_(momentum).add_(online,alpha=1-momentum)
