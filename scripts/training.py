from __future__ import annotations

import copy
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from models.beat_encoder import BeatConfig,BeatJEPA
from models.context_predictor import ContextFit,ConditionedJEPA,QueryPredictor
from data import Records,LogicalBatches
from data.masks import global_masks
from utils.io import (atomic_save,barrier,distributed,gather_rng,load,read,restore_rng,
                 runtime_contract,seed_all,sha,state_hash)
from models.JEPA import JEPA
from configs.pretrain import Config
from utils.schedules import linear_schedule,cosine_schedule,update_learning_rate_,update_weight_decay_
from models.vision_transformer import VisionTransformer


def amp(device,precision):
    return torch.autocast(device.type,dtype=torch.bfloat16) if device.type=='cuda' and precision=='bfloat16' else nullcontext()


def wrap(model,device,world,unused=False):
    return DDP(model,device_ids=[device.index] if device.type=='cuda' else None,
               broadcast_buffers=False,find_unused_parameters=unused) if world>1 else model


def loader(prepared,config,profile,start,stop,rank,world,continuation=False,effective=None):
    dataset=Records(Path(prepared['dump']),Path(prepared['peaks']),config['seed'],
                    config['beat']['train_max_beats'],continuation,
                    config['beat']['train_exclude_other'])
    sampler=LogicalBatches(start,stop,effective or config['effective_batch'],rank,world)
    workers=profile['workers']
    kw=dict(num_workers=workers,pin_memory=torch.cuda.is_available(),
            generator=torch.Generator().manual_seed(config['seed']+rank))
    if workers:
        kw.update(multiprocessing_context='spawn',prefetch_factor=1)
    return DataLoader(dataset,batch_sampler=sampler,**kw)


def beat_optimizer(model,config,continuation=False):
    cfg=config['stage2'] if continuation else config['beat']
    groups=[]
    roles=[('encoder',model.online,float(cfg['learning_rate'])),('predictor',model.predictor,float(cfg['learning_rate']))]
    for name,module,lr in roles:
        for decay in [True,False]:
            params=[p for n,p in module.named_parameters() if p.requires_grad and (p.ndim>=2 and not n.endswith('bias'))==decay]
            if params:
                groups.append(dict(params=params,lr=lr,base_lr=lr,role=name,use_weight_decay=decay,
                                   weight_decay=config['beat']['weight_decay'] if decay else 0.))
    return torch.optim.AdamW(groups,betas=tuple(config['beat']['betas']),eps=config['beat']['eps'],weight_decay=0.)


def schedule(optimizer,step,horizon,settings):
    for group in optimizer.param_groups:
        rate=next(cosine_schedule(horizon,group['base_lr'],settings['final_learning_rate'],
                                 settings['warmup_steps'],1e-6,step=step))
        group['lr']=rate
        group['weight_decay']=next(cosine_schedule(horizon,settings['weight_decay'],settings['final_weight_decay'],step=step)) if group['use_weight_decay'] else 0.


def finite_step(model,optimizer,clip):
    parameters=[p for p in model.parameters() if p.requires_grad and p.grad is not None]
    norm=torch.nn.utils.clip_grad_norm_(parameters,clip if clip>0 else float('inf'))
    if not torch.isfinite(norm):
        raise FloatingPointError('Nonfinite gradient; optimizer and EMA were not committed.')
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return float(norm)


def prepare_models(config,start=0):
    seed_all(config['seed'])
    gc=Config(**config['global_model'])
    g=JEPA(gc,linear_schedule(gc.steps,gc.encoder_momentum,gc.final_encoder_momentum,step=start))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config['seed']+1)
        b=BeatJEPA(BeatConfig.from_spec(config['beat']))
    return g,b


def check_profile(profile,world):
    if world!=profile['world_size']:
        raise ValueError(f"Profile requires {profile['world_size']} processes, received {world}.")


def token_denominator(batch,world,device):
    value=batch['mask'].sum().to(device,dtype=torch.float64)
    if world>1:
        dist.all_reduce(value)
    if value<=0:
        raise ValueError('No valid masked Beat targets in the effective batch.')
    return float(value)


def trace_update(chain,batch):
    h=hashlib.sha256(chain.encode())
    for key in ['key','record_id','global_record_id','peaks','valid','mask']:
        h.update(batch[key].contiguous().numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(output,stage,step,contract,models,optimizers,world,chain,extra=None,immutable=False):
    states=gather_rng(world)
    chains=[None]*world
    if world>1:
        dist.all_gather_object(chains,chain)
    else:
        chains[0]=chain
    if not dist.is_initialized() or dist.get_rank()==0:
        payload=dict(format='beatanchor_'+stage+'_v1',stage=stage,step=step,contract=contract,
                     model={k:v.state_dict() for k,v in models.items()},
                     optimizer={k:v.state_dict() for k,v in optimizers.items()},rng_by_rank=states,
                     sample_cursor=step,sampler='stateless_seed_step_global_slot_v1',stream_chains=chains,
                     scheduler=dict(next_step=step,horizon=contract['config']['stage1']['steps'] if stage=='stage1' else contract['config']['stage2']['steps']),
                     **(extra or {}))
        folder=output/'checkpoints'/stage
        atomic_save(folder/'last.pt',payload)
        horizon=contract['config']['stage1' if stage=='stage1' else 'stage2']['steps']
        if step==horizon:
            atomic_save(folder/'final.pt',payload)
        if immutable:
            atomic_save(folder/f'step_{step:06d}.pt',payload,immutable=True)
    barrier()


def resume(output,stage,contract):
    path=output/'checkpoints'/stage/'last.pt'
    if not path.exists():
        return None
    p=load(path)
    if p['contract']!=contract or p['sample_cursor']!=p['step'] or p['scheduler']['next_step']!=p['step']:
        raise ValueError(f'Resume contract or data/scheduler cursor changed: {path}')
    return p


def train_stage1(config,profile,output: Path,until: int,require_cuda=True):
    rank,world,device=distributed(require_cuda)
    check_profile(profile,world)
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.benchmark=True
    prepared=read(output/'prepared.json')
    contract=runtime_contract(config,profile,output/'prepared.json')
    saved=resume(output,'stage1',contract)
    start=saved['step'] if saved else 0
    horizon=config['stage1']['steps']
    if start==until==horizon and (output/'checkpoints/stage1/final.pt').exists():
        if rank==0: print('Stage 1 complete.',flush=True)
        return
    if start>=until and (output/'checkpoints/stage1'/f'step_{until:06d}.pt').exists():
        if rank==0: print(f'Stage 1 step {until} already committed.',flush=True)
        return
    if not start<=until<=horizon:
        raise ValueError('Requested base endpoint must follow the committed step within the configured horizon.')
    if start==until:
        if saved and until==horizon:
            if rank==0:
                atomic_save(output/'checkpoints/stage1/final.pt',saved)
            barrier()
        if saved and until%config['stage1']['checkpoint_interval']==0:
            if rank==0:
                atomic_save(output/'checkpoints/stage1'/f'step_{until:06d}.pt',saved,immutable=True)
            barrier()
        if rank==0: print(f'Stage 1 step {until} already committed.',flush=True)
        return
    g,b=prepare_models(config,start);g.to(device);b.to(device)
    og=g.get_optimizer(fused=device.type=='cuda');ob=beat_optimizer(b,config)
    if saved:
        g.load_state_dict(saved['model']['global'],strict=True);b.load_state_dict(saved['model']['beat'],strict=True)
        og.load_state_dict(saved['optimizer']['global']);ob.load_state_dict(saved['optimizer']['beat'])
        if saved['global_ema_updates']!=start or saved['beat_ema_updates']!=start:
            raise ValueError('EMA update count does not match the committed optimizer step.')
    gn,bn=wrap(g,device,world),wrap(b,device,world,unused=True)
    if saved:restore_rng(saved['rng_by_rank'][rank])
    else:seed_all(config['seed']+rank+1000)
    chain=saved['stream_chains'][rank] if saved else ''
    iterator=iter(loader(prepared,config,profile,start,until,rank,world))
    for step in range(start,until):
        batch=next(iterator);chain=trace_update(chain,batch)
        # Official Global EMA timing: exactly once inside the native forward, BEFORE targets.
        gc=config['global_model']
        update_learning_rate_(og,next(cosine_schedule(horizon,gc['learning_rate'],gc['final_learning_rate'],gc['learning_rate_warmup_steps'],1e-6,step)))
        update_weight_decay_(og,next(cosine_schedule(horizon,gc['weight_decay'],gc['final_weight_decay'],step=step)))
        enc,pred=global_masks(step,config['seed'],profile['global_micro'],rank,world)
        og.zero_grad(set_to_none=True)
        gx=batch['gx'].to(device,non_blocking=True)
        with amp(device,config['precision']):
            gl=gn(gx,enc.to(device),pred.to(device))
        if not torch.isfinite(gl):raise FloatingPointError('Nonfinite Global L1 loss.')
        gl.backward();gvalue=float(gl.detach());gnorm=finite_step(g,og,gc['gradient_clip'])
        del gl,gx,enc,pred
        schedule(ob,step,horizon,config['beat'])
        ob.zero_grad(set_to_none=True)
        denominator=token_denominator(batch,world,device)
        bvalue=0.;micro=profile['beat_micro'];local=len(batch['bx'])
        for left in range(0,local,micro):
            sync=bn.no_sync() if world>1 and left+micro<local else nullcontext()
            with sync,amp(device,config['precision']):
                parts=bn(*[batch[k][left:left+micro].to(device,non_blocking=True) for k in ['bx','peaks','valid','mask']])
                loss=parts['base_sum']*world/denominator
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite Beat Smooth-L1 loss.')
                loss.backward();bvalue+=float(loss.detach())
            del parts,loss
        bnorm=finite_step(b,ob,config['beat']['gradient_clip'])
        momentum=next(linear_schedule(horizon,config['beat']['encoder_momentum'],config['beat']['final_encoder_momentum'],step))
        b.update_ema(momentum)
        if step==start or (step+1)%config['stage1']['log_interval']==0:
            metrics=torch.tensor([gvalue,bvalue],device=device)
            if world>1:dist.all_reduce(metrics);metrics/=world
            if rank==0:
                item=dict(stage='stage1',step=step+1,global_l1=float(metrics[0]),beat_smooth_l1=float(metrics[1]),
                          global_grad_norm=gnorm,beat_grad_norm=bnorm,
                          global_ema_updates=step+1,beat_ema_updates=step+1)
                log(output,item)
        if (step+1)%config['stage1']['resume_interval']==0 or step+1==until:
            save_checkpoint(output,'stage1',step+1,contract,{'global':g,'beat':b},
                            {'global':og,'beat':ob},world,chain,
                            dict(global_ema_updates=step+1,beat_ema_updates=step+1),
                            immutable=(step+1)%config['stage1']['checkpoint_interval']==0)


def log(output,item):
    (output/'logs').mkdir(parents=True,exist_ok=True)
    with (output/'logs'/f"{item['stage']}.jsonl").open('a',encoding='utf-8') as f:
        f.write(json.dumps(item,allow_nan=False)+'\n')
    print(json.dumps(item,allow_nan=False),flush=True)


def stage1_models(config: dict, profile: dict, output: Path):
    endpoint=output/'checkpoints/stage1/final.pt'
    payload=load(endpoint)
    contract=runtime_contract(config,profile,output/'prepared.json')
    if payload['contract']!=contract or payload['step']!=config['stage1']['steps']:
        raise ValueError('Stage 2 requires the completed Stage 1 endpoint of this run.')
    encoder=VisionTransformer(Config(**config['global_model']))
    encoder.load_state_dict({k.removeprefix('target_encoder.'):v for k,v in
        payload['model']['global'].items() if k.startswith('target_encoder.')},strict=True)
    beat=BeatJEPA(BeatConfig.from_spec(config['beat']))
    beat.load_state_dict(payload['model']['beat'],strict=True)
    return encoder,beat,sha(endpoint)


def fit_predictor(config: dict,profile: dict,output: Path,require_cuda: bool=True,until: int | None=None):
    rank,world,device=distributed(require_cuda)
    check_profile(profile,world)
    anchor,beat,identity=stage1_models(config,profile,output)
    seed_all(config['seed']+2000)
    settings=config['stage2']
    model=ContextFit(anchor,copy.deepcopy(beat.target),config['seed'],
                     settings['guard_samples'],settings['phases']).to(device)
    cfg=settings['predictor_fit']
    horizon=cfg['steps']
    stop=horizon if until is None else until
    contract=runtime_contract(config,profile,output/'prepared.json')
    contract['stage1_sha256']=identity
    folder=output/'checkpoints/stage2'
    checkpoint=folder/'predictor_last.pt'
    final=folder/'predictor_final.pt'
    if final.exists():
        payload=load(final)
        if payload['contract']!=contract or payload['step']!=horizon:
            raise ValueError('Predictor fit endpoint does not match this run.')
        return
    saved=load(checkpoint) if checkpoint.exists() else None
    if saved and saved['contract']!=contract:
        raise ValueError('Predictor fit resume identity changed.')
    start=saved['step'] if saved else 0
    if not start<=stop<=horizon:
        raise ValueError('Predictor fit endpoint is outside the configured horizon.')
    optimizer=torch.optim.AdamW(model.pg.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    if saved:
        model.load_state_dict(saved['model'],strict=True)
        optimizer.load_state_dict(saved['optimizer'])
    net=wrap(model,device,world)
    if saved:
        restore_rng(saved['rng_by_rank'][rank])
    else:
        seed_all(config['seed']+rank+2500)
    local=cfg['effective_batch']//world
    micro=cfg['micro']
    prepared=read(output/'prepared.json')
    iterator=iter(loader(prepared,config,profile,200000+start,200000+stop,rank,world,True,cfg['effective_batch']))
    for step in range(start,stop):
        batch=next(iterator)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        value=0.
        for left in range(0,local,micro):
            sync=net.no_sync() if world>1 and left+micro<local else nullcontext()
            with sync,amp(device,config['precision']):
                loss=net(*[batch[k][left:left+micro].to(device) for k in
                    ['gx','bx','peaks','valid','key']])*micro/local
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite predictor fit loss.')
                loss.backward()
                value+=float(loss.detach())
        finite_step(model,optimizer,1.)
        if step==start or (step+1)%settings['log_interval']==0:
            metric=torch.tensor(value,device=device)
            if world>1:
                dist.all_reduce(metric)
                metric/=world
            if rank==0:
                log(output,dict(stage='stage2_predictor',step=step+1,smooth_l1=float(metric)))
        if (step+1)%cfg['checkpoint_interval']==0 or step+1==stop:
            states=gather_rng(world)
            if rank==0:
                atomic_save(checkpoint,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                    step=step+1,contract=contract,rng_by_rank=states))
            barrier()
    if stop==horizon and rank==0:
        atomic_save(final,dict(pg=model.pg.state_dict(),step=horizon,contract=contract,
            global_state_hash=state_hash(model.anchor),reference_state_hash=state_hash(model.reference)))
    barrier()


def train_gcpr(config: dict,profile: dict,output: Path,require_cuda: bool=True,until: int | None=None):
    rank,world,device=distributed(require_cuda)
    check_profile(profile,world)
    anchor,beat,identity=stage1_models(config,profile,output)
    seed_all(config['seed']+3000)
    reference=copy.deepcopy(beat.target)
    context_path=output/'checkpoints/stage2/predictor_final.pt'
    context=load(context_path)
    if context['contract']['stage1_sha256']!=identity:
        raise ValueError('Predictor fit used a different Stage 1 endpoint.')
    if context['global_state_hash']!=state_hash(anchor) or context['reference_state_hash']!=state_hash(reference):
        raise ValueError('Predictor fit and GCPR must use identical reference teachers.')
    pg=QueryPredictor(beat.config.local_dim,beat.config.intra_heads)
    pg.load_state_dict(context['pg'],strict=True)
    cfg=config['stage2']
    model=ConditionedJEPA(beat,anchor,reference,pg,config['seed'],
                         cfg['guard_samples'],cfg['phases']).to(device)
    optimizer=beat_optimizer(beat,config,True)
    for decay in (True,False):
        parameters=[p for name,p in model.correction.named_parameters()
                    if (p.ndim>=2 and not name.endswith('bias'))==decay]
        optimizer.add_param_group(dict(params=parameters,lr=cfg['head_learning_rate'],
            base_lr=cfg['head_learning_rate'],role='correction',use_weight_decay=decay,
            weight_decay=config['beat']['weight_decay'] if decay else 0.))
    contract=runtime_contract(config,profile,output/'prepared.json')
    contract.update(stage1_sha256=identity,context_sha256=sha(context_path))
    saved=resume(output,'stage2',contract)
    start=saved['step'] if saved else 0
    horizon=cfg['steps']
    stop=horizon if until is None else until
    if not start<=stop<=horizon:
        raise ValueError('Stage 2 endpoint is outside the configured horizon.')
    if saved:
        model.load_state_dict(saved['model']['training'],strict=True)
        optimizer.load_state_dict(saved['optimizer']['beat'])
        if saved['beat_ema_updates']!=start:
            raise ValueError('Stage 2 EMA cursor differs.')
    if start==stop:
        if saved and stop==horizon and rank==0 and not (output/'checkpoints/stage2/final.pt').exists():
            atomic_save(output/'checkpoints/stage2/final.pt',saved)
        barrier()
        return
    net=wrap(model,device,world,unused=True)
    if saved:
        restore_rng(saved['rng_by_rank'][rank])
    else:
        seed_all(config['seed']+rank+4000)
    chain=saved['stream_chains'][rank] if saved else ''
    prepared=read(output/'prepared.json')
    iterator=iter(loader(prepared,config,profile,100000+start,100000+stop,rank,world,True))
    settings={**config['beat'],**cfg}
    for step in range(start,stop):
        model.train()
        batch=next(iterator)
        chain=trace_update(chain,batch)
        denominator=token_denominator(batch,world,device)
        schedule(optimizer,step,horizon,settings)
        optimizer.zero_grad(set_to_none=True)
        local=len(batch['bx'])
        micro=profile['beat_micro']
        baseval=auxval=0.
        for left in range(0,local,micro):
            sync=net.no_sync() if world>1 and left+micro<local else nullcontext()
            with sync,amp(device,config['precision']):
                parts=net(*[batch[k][left:left+micro].to(device) for k in
                    ['bx','peaks','valid','mask','gx','key']])
                loss=parts['base_sum']*world/denominator+cfg['auxiliary_weight']*parts['aux_mean']*micro/local
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite GCPR loss.')
                loss.backward()
                baseval+=float(parts['base_sum'].detach())*world/denominator
                auxval+=float(parts['aux_mean'].detach())*micro/local
        norm=finite_step(model,optimizer,config['beat']['gradient_clip'])
        momentum=next(linear_schedule(horizon,config['beat']['encoder_momentum'],
                                      config['beat']['final_encoder_momentum'],step))
        beat.update_ema(momentum)
        if step==start or (step+1)%cfg['log_interval']==0:
            metrics=torch.tensor([baseval,auxval],device=device)
            if world>1:
                dist.all_reduce(metrics)
                metrics/=world
            if rank==0:
                log(output,dict(stage='stage2',step=step+1,base_smooth_l1=float(metrics[0]),
                    auxiliary_smooth_l1=float(metrics[1]),grad_norm=norm,beat_ema_updates=step+1))
        if (step+1)%cfg['resume_interval']==0 or step+1==stop:
            save_checkpoint(output,'stage2',step+1,contract,{'training':model},{'beat':optimizer},world,chain,
                dict(beat_ema_updates=step+1,total_beat_step=config['stage1']['steps']+step+1,
                     beat_target=beat.target.state_dict()),immutable=step+1==horizon)


def train_stage2(config: dict,profile: dict,output: Path,require_cuda: bool=True) -> None:
    fit_predictor(config,profile,output,require_cuda)
    train_gcpr(config,profile,output,require_cuda)

