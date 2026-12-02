from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class PhasePlan:
    hidden: torch.Tensor
    beat_visible: torch.Tensor
    global_visible: torch.Tensor
    coordinates: torch.Tensor
    query_valid: torch.Tensor
    indices: torch.Tensor


def phase_plan(peaks,valid,keys,seed: int,guard: int=20, phases=((-125,-40),(-40,50),(50,225))) -> PhasePlan:
    device=peaks.device
    p=peaks.detach().float().cpu();v=valid.detach().bool().cpu()
    b,n=p.shape
    hidden=torch.zeros(b,5000,dtype=torch.bool)
    coords=torch.zeros(b,20,5)
    qi=torch.zeros(b,20,dtype=torch.long);qv=torch.zeros(b,20,dtype=torch.bool)
    centers=-125+(torch.arange(40,dtype=torch.float64)+.5)*350/40
    offsets=phases
    for row in range(b):
        step,slot=[int(z) for z in keys[row]]
        rng=np.random.default_rng(np.random.SeedSequence([seed,step,slot,101]))
        candidates=torch.where(v[row])[0].numpy()
        if not len(candidates):
            raise ValueError('A phase-prediction record must contain at least one eligible heartbeat.')
        beat=int(rng.choice(candidates));phase=int(rng.integers(3));lo,hi=offsets[phase]
        peak=int(p[row,beat])
        hidden[row,max(0,peak+lo-guard):min(5000,peak+hi+guard)]=True
        selected=torch.where((centers>=lo)&(centers<hi))[0]
        count=len(selected)
        qi[row,:count]=beat*40+selected;qv[row,:count]=True
        coords[row,:count,0]=(peak+centers[selected]).float()/5000
        coords[row,:count,1]=centers[selected].float()/350
        coords[row,:count,2+phase]=1.
    bins=torch.arange(40)
    left=(p.long()[...,None]-125+bins*350//40).clamp(0,5000)
    right=(p.long()[...,None]-125+((bins+1)*350+39)//40).clamp(0,5000)
    prefix=torch.nn.functional.pad(hidden.long().cumsum(1),(1,0))
    covered=(prefix.gather(1,right.reshape(b,-1))-prefix.gather(1,left.reshape(b,-1))).reshape(b,n,40)
    beat_visible=(covered==0)&v[...,None]
    global_visible=~hidden.reshape(b,200,25).any(-1)
    return PhasePlan(*[x.to(device) for x in [hidden,beat_visible,global_visible,coords,qv,qi]])


def gather(tokens,plan: PhasePlan):
    flat=tokens.flatten(1,2)
    return flat.gather(1,plan.indices[...,None].expand(-1,-1,flat.shape[-1]))
