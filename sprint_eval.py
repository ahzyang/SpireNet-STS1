"""Bounded EMA evaluation using the same A10 seed order and greedy FP32 GPU policy."""
from sprint19 import OUT,RUN,ABC,log,read,save,SHA,base,left,paused
from scripts.a10_curve import SEEDS,panel,add_paired,atomic,store_csv
from spire1 import evaluate as ev
from pathlib import Path
import gc,hashlib,json,shutil,time,warnings
import torch,numpy as np

@torch.inference_mode()
def fixed(net,folder):
    with np.load(ABC/'panel.npz',allow_pickle=False) as f:
        obs,mask=f['x'],f['m']
    teacher=read(ABC/'teacher/result.json')
    assert hashlib.sha256(obs.tobytes()+mask.tobytes()).hexdigest()==teacher['state_hash']
    p=ABC/'teacher/fixed.npz'
    assert SHA(p)==teacher['fixed_sha']
    with np.load(p,allow_pickle=False) as f:
        t,tv=(torch.tensor(f[k],device='cuda') for k in ['logits','value'])
    m=torch.tensor(mask,device='cuda')
    ls=[];vs=[]
    for i in range(0,len(obs),128):
        x=torch.tensor(obs[i:i+128],device='cuda')
        y=net(x,m[i:i+128])
        assert torch.equal(y['legal'],m[i:i+128])
        ls.append(y['logits']);vs.append(y['value'])
    a,v=torch.cat(ls),torch.cat(vs)
    assert torch.isfinite(a[m]).all() and torch.isfinite(v).all()
    multiple=m.sum(1)>1
    assert int(multiple.sum())==11934
    q=t.softmax(1);u,w=q.topk(2,dim=1).values.unbind(1)
    clear=(u-w)>.20
    fight=torch.tensor(obs[:,7].astype(bool),device='cuda')
    route=torch.tensor(np.isin(obs[:,6],[1,5,6,7]),device='cuda')
    eq=t.argmax(1)==a.argmax(1)
    lp=a.log_softmax(1).masked_fill(~m,0)
    kl=(q*(q.clamp_min(1e-30).log()-lp)).sum(1)
    ent=-(a.softmax(1)*lp).sum(1)
    res=dict(state_hash=teacher['state_hash'],states=len(obs),value_mse=float((tv-v).square().mean()),
             entropy=float(ent[multiple].mean()))
    for k,sub in [('all',multiple),('clear',clear),('close',~clear),('battle',fight),('build',~fight&~route),('route',~fight&route)]:
        s=multiple&sub
        res[k+'_n']=int(s.sum())
        res[k+'_agreement']=100*int(eq[s].sum())/int(s.sum())
        res[k+'_kl']=float(kl[s].mean())
    np.savez_compressed(folder/'fixed.npz',logits=a.cpu().numpy(),value=v.cpu().numpy())
    res['fixed_sha']=SHA(folder/'fixed.npz')
    return res

def compare(wins,baseline):
    v={}
    add_paired(v,wins,baseline)
    return v

@torch.inference_mode()
def evaluate(path,steps,mark,at_end=False):
    folder=OUT/mark
    folder.mkdir(exist_ok=True)
    stamp=folder/'result.json'
    digest=SHA(path)
    if stamp.exists():
        assert read(stamp)['sha256']==digest
        return
    tic=time.monotonic()
    net,ck=ev.restore(path,'cuda')
    assert ck['samples']==steps and ck['args']['hero']=='ironclad' and ck['args']['size']=='19m-plus1'
    assert next(net.parameters()).device.type=='cuda' and next(net.parameters()).dtype==torch.float32
    del ck
    def predict(x,m):
        assert x.is_cuda and m.is_cuda
        return net(x,m,actor_only=True)
    accelerator=OUT/'tail_benchmark.json'
    tail=None
    if accelerator.exists() and not (OUT/'tail_disabled.json').exists():
        v=read(accelerator)
        if v['logits_identical'] and v['speedup']>1.25 and v['frames']>=256:
            from sprint_tail import Tail
            tail=Tail(net)
    games=[]
    def status(stage):
        save(OUT/'activity.json',dict(mark=mark,steps=steps,completed=len(games),stage=stage,time=time.time()))
    status('gpu_eval')
    log('GPU evaluation',mark,steps)
    # Keep all other warnings. Known fallback captured in the earlier segment logs.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message=r'.*HIPBLAS_STATUS_NOT_SUPPORTED.*',category=UserWarning)
        for i in range(0,512,128):
            if not at_end and paused():return
            eps=ev.play(tail or predict,SEEDS[i:i+128],'ironclad',10,'cuda',4096,True,False,False)
            games.extend(eps)
            status('gpu_eval')
        name='plus1_'+mark
        for e in games:e['policy']=name
        atomic(folder/(name+'.jsonl'),''.join(json.dumps(e)+'\n' for e in games))
        summary=ev.report(games)
        summary.update(sha256=digest,samples=steps,step=steps//base.ROWS)
        save(folder/'summary.json',dict(engine=ev.ENGINE,mode='greedy',panel='course',start=SEEDS[0],
             cap=4096,asc=10,hero='ironclad',final_act=False,device='cuda:0',models={name:summary}))
        row,wins,bosses=panel(folder,digest,steps,base.META['engine'])
        store_csv(folder/'boss.csv',bosses)
        if tail:row['tail']=tail.summary()
        row.update(mark=mark,wins_by_seed=wins,device='cuda:0',precision='FP32',inference_s=round(time.monotonic()-tic,3))
        for k in ['start','teacher','A1050','B1050','C1050']:
            row['vs_'+k]=compare(wins,read(ABC/k/'result.json')['wins_by_seed'])
        status('gpu_fixed')
        del tail
        row.update(fixed(net,folder))
        row['seconds']=round(time.monotonic()-tic,3)
        save(stamp,row)
        status('done')
        log('GPU verified',steps,row['wins'],row['all_kl'],row['seconds'])

def hook(path,steps):
    mark=path.stem.split('-')[-1]
    assert int(mark)<=steps<int(mark)+base.ROWS
    # Preserve every 10M EMA, keep complete optimizer state at the milestones.
    if int(mark)%50000000==0:
        dst=OUT/mark
        dst.mkdir(exist_ok=True)
        f=RUN/'latest.pt'
        p=dst/'resume.pt'
        if not p.exists():
            shutil.copyfile(f,dst/'resume.partial')
            (dst/'resume.partial').replace(p)
        assert SHA(f)==SHA(p)
    if not paused() and left()>410:
        evaluate(path,steps,mark)
    gc.collect()

def final():
    s=read(OUT/'clock.json')
    assert (RUN/'DRAIN').exists()
    import amd19
    step,opt,_,size=amd19.read_state(RUN/'latest.pt',RUN.name,expanded=True)
    steps=step*base.ROWS
    row=amd19.tail(RUN/'train.jsonl')
    assert row['steps']==steps and row['ema_steps']==opt and size=='19m-plus1'
    ck=base.inspect(RUN/'latest.pt',expanded=True)
    policy=torch.load(RUN/'policy.pt',map_location='cpu',weights_only=True)
    assert policy['samples']==steps and all(torch.equal(v,policy['ema'][k]) for k,v in ck['ema'].items())
    del ck,policy
    gc.collect()
    if not (OUT/'STOP').exists():evaluate(RUN/'policy.pt',steps,'endpoint',True)
    save(OUT/'complete.json',dict(paused=True,steps=steps,optimizer=opt,sha256=SHA(RUN/'latest.pt'),
                                 policy=SHA(RUN/'policy.pt'),time=time.time(),deadline=s['deadline']))
