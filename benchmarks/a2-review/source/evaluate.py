"""A2 statistics. Reads only committed rows and sealed plans. Never opens a game."""
from spec import *
from panel_stats import exact,bootstrap,holm,describe
from runner import sealed,replay
import csv,io
def csvdata(items,fields=None):
    q=io.StringIO(newline='')
    table=csv.DictWriter(q,fields or list(items[0].keys()),extrasaction='ignore')
    table.writeheader();table.writerows(items)
    return q.getvalue().encode('utf-8-sig')
def win(x):return int(x['won'])
def stats(panels, contrasts, paired, reps=20000):
    keys=list(panels)
    ids=[r['seed'] for r in panels[keys[0]]]
    need(len(ids)==len(set(ids)) and all([r['seed'] for r in rr]==ids for rr in panels.values()),'panels not paired')
    if not ids:return {}
    x=np.array([[[row[k] for row in panels[z]] for z in keys] for k in ('won','floor','cut')],float).transpose(2,0,1)
    n=len(ids)
    m=np.array([[weights.get(z,0) for z in keys] for weights in contrasts.values()]).T
    need(np.allclose(m.sum(0),0.),'not a contrast')
    y=x@m
    # All contrasts within a question share the same bootstrap draws.
    draw=bootstrap(x[:,:2,:].reshape(n,-1),reps).reshape(-1,2,len(keys))@m
    bounds=np.quantile(draw,[.025,.975],axis=0)
    out={}
    for j,k in enumerate(contrasts):
        v=y[:,:,j]
        q=dict(n=n,pp=100*float(v[:,0].mean()),ci=(bounds[:,0,j]*100).tolist(),floor=float(v[:,1].mean()),
               ci_floor=bounds[:,1,j].tolist(),cut_pp=100*float(v[:,2].mean()),cut_diff=float(v[:,2].sum()))
        if k in paired:
            l,r=paired[k];a1=np.array(list(map(win,panels[l])));a2=np.array(list(map(win,panels[r])))
            u=int((a1>a2).sum());w=int((a1<a2).sum())
            q.update(left=u,right=w,both=int(a1@a2),neither=int((1-a1)@(1-a2)),p=exact(u,w),
                     effect_undetermined=bool(u+w==0))
            need(u-w==int(v[:,0].sum()),'contrast error')
            if not u+w:q['ci']=None
        else:
            se=float(v[:,0].std(ddof=1))/math.sqrt(n) if n>1 else 0
            q.update(p=math.erfc(abs(q['pp'])/100/math.sqrt(2)/se) if se else None)
        out[k]=q
    return out
def swapstats(panels,reps=20000):
    paired={l+'-'+r:(l,r) for l,r in [('TSS','STS'),('TSS','SS'),('TS','STS'),('STS','SS'),('TS','TSS'),('TS','SS')]}
    cs={k:{l:1,r:-1} for k,(l,r) in paired.items()}
    cs.update(I=dict(TS=1,TSS=-1,STS=-1,SS=1),C=dict(TS=.5,TSS=.5,STS=-.5,SS=-.5),P=dict(TS=.5,TSS=-.5,STS=.5,SS=-.5))
    q=stats(panels,cs,paired,reps)
    holm([q[k] for k in ('TSS-SS','TS-STS','STS-SS','TS-TSS','I')])
    need(abs(q['C']['pp']+q['P']['pp']-q['TS-SS']['pp'])<1e-8,'decomposition')
    return q
def final_stats(rows,rule,reps=20000):
    records=[];n=Counter();bins=defaultdict(Counter)
    for r in rows:
        hit=bool(r['probes'])
        q=r['probes'][0] if hit else None
        if hit:
            need(q['rules']==[rule] and len(r['probes'])==1,'wrong rule')
            n['hit']+=1;n['same']+=int(q['same'])
            n['replay_drift']+=int(not q['S']['parent_same'])
            n['win_drift']+=int(q['S']['won']!=r['won'])
            n['both_pass']+=int(q['S']['local']==q['T']['local']=='pass')
        s,t=(q['S'],q['T']) if hit else (r,r)
        rec=dict(seed=r['seed'],hit=hit,type=q['cat'] if hit else None,room=q['room'] if hit else None,act=q['act'] if hit else None,
                 tick=q['tick'] if hit else None,s=q['s'] if hit else None,t=q['t'] if hit else None,same=q['same'] if hit else None,
                 no_drift=bool(not hit or q['S']['parent_same']),no_cut=not(s['cut'] or t['cut']))
        for k,v in [('S',s),('T',t),('raw',r)]:
            rec.update({k+'_'+f:v[f] for f in ('won','cut','floor','act')})
        if hit:
            for k in ['a'+str(q['act']),q['room'],'local_'+s['local']+'_'+t['local']]:
                z=bins[k];z['n']+=1;z['T']+=int(t['won']>s['won']);z['S']+=int(s['won']>t['won'])
        records.append(rec)
    def tab(rs,l='T',r='S'):
        if not rs:return None
        panels={k:[dict(seed=y['seed'],**{f:y[k+'_'+f] for f in ('won','floor','cut')}) for y in rs] for k in (l,r)}
        res=stats(panels,{'D':{l:1,r:-1}},{'D':(l,r)},reps)['D']
        res['arms']={k:{f:sum(x[f] for x in v) for f in ('won','cut','floor')} for k,v in panels.items()}
        return res
    n['all']=len(records)
    study=dict(counts=n,by_context=bins,full=tab(records),hit=tab([r for r in records if r['hit']]))
    if n['replay_drift']:
        study.update(stable=tab([r for r in records if r['no_drift']]),raw=tab(records,'T','raw'))
    if not all(r['no_cut'] for r in records):study['no_cut']=tab([r for r in records if r['no_cut']])
    return study,records
def hardware():
    peak={};n=0;sums=Counter();low_s=0
    if (L/'amd.jsonl').exists():
        with (L/'amd.jsonl').open('rb') as f:
            for line in f:
                q=json.loads(line);n+=1
                for k in ('peak_allocated','peak_reserved','used_mib','ram_free_mib','free_mib','commit_free_mib','edge_c','hotspot_c','board_w','vram_c','peak_rss_mib'):
                    if q.get(k) is None:continue
                    op=min if 'free' in k else max
                    peak[k]=op(peak.get(k,q[k]),q[k])
                for k in ('gpu_pct','board_w'):
                    if q[k]!=None:sums[k]+=q[k];sums[k+'_n']+=1
                if q['ram_free_mib']<1024:low_s+=1
    return dict(peak=peak,samples=n,physical_low_samples=low_s,means={k:sums[k]/max(1,sums[k+'_n']) for k in ('gpu_pct','board_w')})
def evaluate():
    b=read(B)
    need('finished' in b,'controller still active')
    sealed(b);h=replay(b)
    plan=read(PLAN) if PLAN.exists() else None
    rule=read(RULE) if RULE.exists() else None
    by_stage=Counter();counts=Counter()
    for k,v in h.items():
        stage,_,arm=v['task']
        by_stage[stage+'/'+arm]+=v['seconds'];counts[stage+'/'+arm]+=128
    report=dict(status=b['status'],budget=b,plan=plan,rule=rule,hardware=hardware(),seconds=by_stage,counts=counts,
                pending=[key(*t) for t in tasklist(plan) if key(*t) not in h],hashes=dict(registration=sha(REG),budget=sha(B)))
    if plan and plan.get('viable'):
        def loadstage(stage,arm):
            return [r for i in range(plan[stage]//128) if key(stage,i,arm) in h for r in rows(key(stage,i,arm))]
        panels={k:loadstage('swap',k) for k in ARMS}
        if all(len(v)==plan['swap'] for v in panels.values()):
            report['swap']={k:describe(v) for k,v in panels.items()}
            report['contrasts']=swapstats(panels)
            wide=[]
            for vs in zip(*panels.values(),strict=True):
                row={'seed':vs[0]['seed']}
                for r in vs:row.update({r['arm']+'_'+k:r[k] for k in ('won','cut','floor','act','steps','action_sha')})
                wide.append(row)
            write(O/'swap.csv',csvdata(wide))
        del panels
        local=loadstage('local','discover')
        if len(local)==plan['local']:
            s=select_rule(local)
            if rule:need(all(encode(s[k])==encode(rule[k]) for k in s),'locked rule changed')
            c=Counter();examples=[]
            for r in local:
                c.update(r['counts'])
                for q in r['probes']:
                    examples.append(dict(seed=r['seed'],act=q['act'],room=q['room'],floor=q['floor'],tick=q['tick'],cat=q['cat'],rules=' '.join(q['rules']),
                        s=q['s'],t=q['t'],same=q['same'],S=q['S']['local'],T=q['T']['local'],hp=q['hp'],hp_S=q['S']['hp_after'],hp_T=q['T']['hp_after']))
            report['discovery']=dict(n=len(local),raw=c,distinct=len(examples),proposals=s)
            if examples:write(O/'local.csv',csvdata(examples))
            del examples
        del local
        final=loadstage('final','confirm')
        if len(final)==plan['final']:
            result,wide=final_stats(final,rule['rule'])
            report['confirm']=result
            write(O/'final.csv',csvdata(wide))
            primary=[report['contrasts']['TSS-STS'].copy(),result['full'].copy()]
            holm(primary)
            report['holm_two']=[q['holm'] for q in primary]
            need(not report['pending'] and b.get('core_complete') and b['status']=='complete','final status')
    save(O/'report.json',report)
    print(b['status'],len(h),list(report))
if __name__=='__main__':evaluate()

