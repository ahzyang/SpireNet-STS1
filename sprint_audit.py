"""Recheck saved rollouts and optimizer states. No model forward passes."""
import json,sys,math,statistics as st,gc
import numpy as np
import torch
import amd19
from sprint19 import base,RUN,OUT,ABC,read,save,log,SHA
from scripts.a10_curve import records,active,panel,add_paired,store_csv,SEEDS
from spire1.expansion_state import validate
torch.set_num_threads(1)

def paired(w,r):
    v={}
    add_paired(v,w,r)
    rng=np.random.default_rng(1587)
    d=np.asarray(w)-np.asarray(r)
    boot=np.concatenate([100*d[rng.integers(len(d),size=(100,len(d)))].mean(1) for _ in range(100)])
    v['lo'],v['hi']=np.quantile(boot,[.025,.975]).tolist()
    return v

def main():
    assert not active(RUN) and (RUN/'DRAIN').exists()
    complete=read(OUT/'complete.json')
    src=read(RUN/'inheritance.json')
    assert src['source_sha256']==SHA(OLD_SOURCE) and src['gpu_equal_states_per_model']==96
    assert SHA(RUN/'latest.pt')==complete['sha256'] and SHA(RUN/'policy.pt')==complete['policy']
    done=read(OUT/'clock.json')
    rows=list(records(RUN/'train.jsonl'))
    sessions=list(records(RUN/'amd_sessions.jsonl'))
    step=12850;opt=125315
    for v in sessions:
        assert (v['start'],v['pre'])==(step,opt)
        step,opt=v['stop'],v['post']
    assert step==len(rows)+12850 and sessions[-1]['paused'] and opt==complete['optimizer']
    assert step*base.ROWS==complete['steps']
    prev=125315;unfreeze={}
    for i,z in enumerate(rows,12851):
        assert z['update']==i and z['steps']==base.ROWS*i and z['pre_step']==prev
        prev+=z['minibatches']
        assert z['ema_steps']==prev and z['physical_cards']==[0]
        assert z['kick_pi']==1.5 and z['kick_v']==.5 and z['kick_factor']==1 and z['mix']=={'10':1.0}
        assert z['expand_plan']=='staged' and all(math.isfinite(z[k]) for k in ('grad_norm','loss','critic','approx_kl','kick_kl','kick_v_mse'))
        for key,t in [('lower_lr',500),('top_lr',100),('turn_lr',0)]:
            assert (z[key]>0)==(prev-125315>t)
            if z[key]>0:unfreeze.setdefault(key,i-12850)
    assert opt==prev
    for p,i in [(RUN/'previous.pt',-2),(RUN/'latest.pt',-1)]:
        s,o,_,size=amd19.read_state(p,RUN.name,expanded=True)
        assert size=='19m-plus1' and (s,o)==(rows[i]['update'],rows[i]['ema_steps'])
    controls={k:read(ABC/k/'result.json')['wins_by_seed'] for k in ['teacher','start','A1050','B1050','C1050']}
    checks=[];pairs=[]
    for file in sorted(OUT.glob('*/result.json')):
        v=read(file)
        folder=file.parent
        mark=folder.name
        ema=(RUN/'policy.pt') if mark=='endpoint' else RUN/('curve-'+mark+'.pt')
        if mark!='endpoint':assert int(mark)<=v['steps']<int(mark)+base.ROWS
        assert SHA(ema)==v['sha256'] and v['device']=='cuda:0'
        stats,w,_=panel(folder,v['sha256'],v['steps'],base.META['engine'])
        assert w==v['wins_by_seed'] and all(v[k]==a for k,a in stats.items())
        assert SHA(folder/'fixed.npz')==v['fixed_sha'] and v['states']==12288 and v['all_n']==11934
        assert v['state_hash']==read(ABC/'start/result.json')['state_hash']
        with np.load(folder/'fixed.npz',allow_pickle=False) as z:
            assert np.isfinite(z['value']).all() and np.isfinite(z['logits'].max(1)).all()
        for k,ref in controls.items():
            comp=paired(w,ref)
            assert all(comp[a]==b for a,b in v['vs_'+k].items())
            pairs.append(dict(steps=v['steps'],mark=mark,reference=k,**comp))
        if (folder/'resume.pt').exists():
            ck=base.inspect(folder/'resume.pt',expanded=True)
            validate(ck)
            ex=torch.load(ema,map_location='cpu',weights_only=True)
            assert ck['samples']==v['steps'] and all(torch.equal(t,ex['ema'][k]) for k,t in ck['ema'].items())
            del ex,ck
            gc.collect()
        checks.append(dict(mark=mark,steps=v['steps'],wins=v['wins'],cuts=v['cuts'],seconds=v['seconds'],sha=v['sha256']))
    store_csv(OUT/'paired.csv',pairs)
    archive=[c['steps'] for c in checks if c['mark']!='endpoint']
    assert checks[-1]['mark']=='endpoint' and checks[-1]['steps']==complete['steps']
    snapshots=sorted(int(p.stem.split('-')[1]) for p in RUN.glob('curve-*.pt'))
    assert snapshots==list(range(1010000000,complete['steps']+1,10000000))
    wall=sum(s['wall_s'] for s in sessions)
    pure=sum(rows[s['stop']-12851]['seconds'] for s in sessions)
    steps=len(rows)*base.ROWS
    perf=[z for z in rows if z['micro']==384 and z['update'] not in {s['start']+1 for s in sessions}]
    hardware=list(records(RUN/'amd.jsonl'))
    gkeys=['gpu_pct','board_w','used_mib','edge_c','hotspot_c','vram_c','private_mib','rss_mib','ram_free_mib','commit_free_mib']
    g={k:dict(mean=round(st.mean(r[k] for r in hardware),2),max=max(r[k] for r in hardware),min=min(r[k] for r in hardware)) for k in gkeys}
    nw=hardware[-1]['time']-done['start']
    gpu_gates=round(sum(r['seconds'] for r in checks if r['mark']!='endpoint'),1)
    stats=dict(steps=complete['steps'],added=steps,rounds=len(rows),opt=opt,stage_start=unfreeze,training_s=round(pure,1),
        session_s=round(wall,1),wall_s=round(nw,1),net_sps=round(steps/pure,1),wall_sps=round(steps/nw,1),
        trained=sum(z['trained_rows'] for z in rows),kl_stops=sum(z['kl_stop'] for z in rows),
        retries=sum(s['retries'] for s in sessions),peak_reserved=max(s['reserved_mib'] for s in sessions),
        peak_allocated=max(s['allocated_mib'] for s in sessions),profile={k:round(st.mean(z[k] for z in perf),4) for k in
          ('learn_s','collect_s','decision_s','wait_s','input_s','env_s','finish_s')},hardware=g,
        eval_wall_s=gpu_gates,endpoint_eval_s=checks[-1]['seconds'],snapshots=len(snapshots),evaluated=len(checks),games=len(checks)*512,
        rows=checks,clock=done,completed=complete)
    save(OUT/'verified.json',stats)
    log('PASS',len(checks),'points',steps,'new steps',opt,'updates')
if __name__=='__main__':
    OLD_SOURCE=ABC.parents[1]/'checkpoints/a10_860a_to_1b/latest.pt'
    main()
