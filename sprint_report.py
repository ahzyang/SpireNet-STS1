"""Rebuild the live local report from saved logs. Does not run models."""
from pathlib import Path
import sys,json,math,time,statistics as st
from datetime import datetime
from scripts.a10_curve import records,store_csv,atomic,active
from sprint19 import RUN,OUT,OLD,ABC,read,log,base,paused
from collections import Counter
import html

def metrics():
    rows=list(records(RUN/'train.jsonl'))
    if not rows:return
    start=read(OUT/'clock.json')
    r=rows[-1]
    own=[];prev=125315
    for i,z in enumerate(rows):
        assert z['pre_step']==prev and z['update']==12851+i and z['steps']==z['update']*base.ROWS
        assert z['kick_pi']==1.5 and z['kick_v']==.5 and z['kick_factor']==1 and z['mix']=={'10':1.0}
        assert z['physical_cards']==[0] and z['expand_plan']=='staged'
        prev=z['ema_steps']
        assert prev==z['pre_step']+z['minibatches']
        n=prev-125315
        assert (z['lower_lr']>0)==(n>500) and (z['top_lr']>0)==(n>100)
        fields='steps update micro pre_step ema_steps lower_lr top_lr turn_lr expand_grad_combat expand_grad_target expand_grad_build expand_grad_route approximate_loss kick_kl approx_kl kl_stop grad_norm trained_rows learn_s collect_s decision_s env_s wait_s gpu_peak_mib gpu_alloc_retries'.replace('approximate_loss','loss')
        values={k:z[k] for k in fields.split()}
        assert all(math.isfinite(v) for v in values.values())
        values['round_s']=round(z['seconds']-rows[i-1]['seconds'],3) if i and z['seconds']>rows[i-1]['seconds'] else None
        own.append(values)
    store_csv(OUT/'training.csv',own)
    stages=[z for z in own if z['round_s'] and z['micro']==384]
    recent=stages[-40:] or [own[-1]]
    t=sum(z['round_s'] or 0 for z in recent)
    avg=lambda k:round(st.mean(z[k] for z in recent),4)
    h=list(records(RUN/'amd.jsonl'))
    samples=h[-120:] or h
    info=dict(updated=datetime.now().astimezone().isoformat(timespec='seconds'),end=start['end'],
      steps=r['steps'],rounds=len(own),opt=prev,added_opt=n,stage='全网' if n>500 else '新增模块与顶层' if n>100 else '新增模块',
      speed=round(base.ROWS*len(recent)/t,1) if t else 0,effective=round(sum(z['trained_rows'] for z in recent)/t,1) if t else 0,
      recent=len(recent),learn=avg('learn_s'),collect=avg('collect_s'),env=avg('env_s'),wait=avg('wait_s'),
      retries=max(z['gpu_alloc_retries'] for z in own),kl_stops=sum(z['kl_stop'] for z in own),alloc_peak=max(z['gpu_peak_mib'] for z in own),
      gpu_pct=round(st.mean(q['gpu_pct'] for q in samples),1),watts=round(st.mean(q['board_w'] for q in samples),1),
      edge=h[-1]['edge_c'],hot=h[-1]['hotspot_c'],peak_hot=max(q['hotspot_c'] for q in h),peak_vram=max(q['used_mib'] for q in h),
      peak_private=max(q['private_mib'] for q in h),min_ram=min(q['ram_free_mib'] for q in h),min_commit=min(q['commit_free_mib'] for q in h),
      active=active(RUN),paused=(RUN/'DRAIN').exists(),done=(OUT/'complete.json').exists(),
      activity=read(OUT/'activity.json') if (OUT/'activity.json').exists() else None)
    results=sorted((read(f) for f in OUT.glob('*/result.json')),key=lambda z:z['steps'])
    scored=[];games=[]
    for z in results:
        entry={k:z[k] for k in 'steps mark wins n win_pct avg_floor cuts act2_pct act3_pct all_agreement all_kl value_mse clear_agreement close_agreement battle_agreement build_agreement route_agreement seconds sha256'.split()}
        for ref in ['start','teacher','A1050','B1050','C1050']:
            for k,v in z['vs_'+ref].items():entry[ref+'_'+k]=v
        scored.append(entry)
        games.extend(dict(steps=z['steps'],seed=62000000+i,won=v) for i,v in enumerate(z['wins_by_seed']))
    store_csv(OUT/'scores.csv',scored)
    store_csv(OUT/'episodes.csv',games)
    comparison=read(ABC/'summary.json')
    baseline=comparison['start']
    curves={k:[[e['steps']/1e6,e['win_pct']] for e in comparison['points'][k]] for k in 'ABC'}
    curves['Plus']=[[z['steps']/1e6,z['win_pct']] for z in [baseline]+scored]
    curves['4M']=[[1000,comparison['teacher']['win_pct']],[max(1050,r['steps']/1e6),comparison['teacher']['win_pct']]]
    info['evaluations']=len(scored)
    if scored:info['last_score']=scored[-1]
    atomic(OUT/'status.json',json.dumps(info,ensure_ascii=False,indent=2))
    speed=[]
    for i in range(0,len(stages),10):
        b=stages[i:i+10]
        speed.append([b[-1]['steps']/1e6,base.ROWS*len(b)/sum(z['round_s'] for z in b)])
    template=Path('sprint_view.html').read_text(encoding='utf-8-sig')
    data=dict(status=info,curves=curves,speed=speed,results=scored)
    atomic(OUT/'index.html',template.replace('/*DATA*/',json.dumps(data,ensure_ascii=False,allow_nan=False)))
    log(len(rows),info['speed'],n,len(scored),info['paused'],info['done'])
    return info['done']

if __name__=='__main__':
    with base.locked(OUT/'report.lock'):
        for _ in range(1500):
            try:
                if metrics() or '--watch' not in sys.argv:break
            except PermissionError:
                if '--watch' not in sys.argv:raise
            if (OUT/'STOP').exists():break
            time.sleep(34)
