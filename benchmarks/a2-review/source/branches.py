"""Same-prefix first semantic disagreements. GPU-only greedy inference. No changes to original simulator."""
from spec import *

def keybytes(e):
    return e.observe().tobytes(),e.mask().tobytes()
def fresh(native,seed):
    e=native.Env();e.reset(seed,10,False,'ironclad')
    return e
def safe_step(e,action):
    need(not e.done and e.step(int(action)),'illegal step')
def frame(e,cache):
    x=e.observe();m=e.mask()
    return (x,m,(x.tobytes(),m.tobytes()),cache)
def decide(bundle,frames,mixed):
    torch,native,mask,nets,guard=bundle
    guard()
    pending=[f for f in frames if f[2] not in f[3]]
    if not pending:return
    xs=torch.tensor(np.stack([f[0] for f in pending]),device='cuda')
    ms=torch.tensor(np.stack([f[1] for f in pending]),device='cuda')
    need(xs.shape==(len(pending),1761) and ms.shape==(len(pending),146),'layout')
    out={k:nets[k](xs,ms,actor_only=True) for k in ('ST' if mixed else 'S')}
    values=a.choose(torch,'allS' if mixed else 'SS',xs,mask(xs,ms),out)
    for f,(z,s,t,use) in zip(pending,values,strict=True):
        need(not use and s==z and f[1][s] and f[1][t],'invalid actor action')
        a.remember(f[3],f[2],(s,t))
def parents(bundle,seeds,rule):
    _,native,_,_,guard=bundle
    active={s:(fresh(native,s),{}) for s in seeds}
    records={s:dict(seed=s,actions=bytearray(),counts=Counter(),probes=[],hits=0,weights=W) for s in seeds}
    seen={s:set() for s in seeds}
    for j in range(4096):
        if not active:break
        frames={s:frame(e,c) for s,(e,c) in active.items()}
        decide(bundle,list(frames.values()),True)
        for sd,(x,m,k,c) in frames.items():
            e=active[sd][0];r=records[sd];v=r['counts']
            s,t=c[k];r['actions'].append(s)
            if x[7]:
                base='P' if is_p(s) or is_p(t) else 'C'
                room=contexts(x)[1]
                scene=f'{int(x[4])}/{room}/'
                v[base]+=1;v[scene+base]+=1
                if s!=t:
                    v[base+'_raw']+=1
                    cat=kind(x,s,t)
                    if cat:
                        v[cat]+=1;v[scene+cat]+=1
                        labels=candidate_rules(x,cat)
                        keys=[h for h in labels if h not in seen[sd] and (not rule or h==rule)]
                        if rule and rule in labels:r['hits']+=1
                        if keys:
                            seen[sd].update(keys)
                            r['probes'].append(dict(tick=j,cat=cat,room=room,act=int(x[4]),floor=int(x[3]),rules=keys,
                                hp=int(x[0]),max_hp=int(x[1]),turn=int(x[902]),block=int(x[900]),energy=int(x[901]),
                                potions=[int(q) for q in x[17:22]],s=s,t=t,obs_hash=digest(k[0]+k[1]),
                                s_item=int(x[1253+6*(s//5)]) if s<50 else None,
                                t_item=int(x[1253+6*(t//5)]) if t<50 else None))
            else:need(x[6] in (1,2,3,4,5,6,7,8),'unknown screen')
            safe_step(e,s)
            if e.done or j==4095:
                ep=e.episode();seq=bytes(r['actions'])
                need(ep['seed']==sd and ep['steps']==len(seq) and bytes(ep['actions'])==seq and ep['ascension']==10 and not ep['final_act'],'parent trace')
                w,cut=a.outcome(e.done,ep['won'],len(seq))
                r.update(actions=seq.hex(),action_sha=digest(seq),steps=len(seq),won=w,cut=cut,floor=ep['floor'],act=ep['act'])
                del active[sd]
    return list(records.values())
def local_state(e,tick):
    x=e.observe()
    if e.done:
        if e.won:return 'pass'
        return 'death' if e.lost and x[0]<=0 else 'other'
    if not x[7]:return 'pass' if x[0]>0 else 'other'
    if tick>=4096:return 'cut'
    return None
def forks(bundle,data,control):
    _,native,_,_,guard=bundle
    for r in data:
        guard()
        prefix=bytes.fromhex(r['actions'])
        e=fresh(native,r['seed']);offset=0
        for q in r['probes']:
            j=q['tick'];s,t=q['s'],q['t']
            for act in prefix[offset:j]:safe_step(e,act)
            offset=j
            public=keybytes(e);x=e.observe()
            need(s==prefix[j] and digest(b''.join(public))==q['obs_hash'] and kind(x,s,t)==q['cat'] and
                 set(q['rules']).issubset(candidate_rules(x,q['cat'])) and e.mask()[s] and e.mask()[t],'prefix replay or identity')
            kids=[e.clone(),e.clone()]
            need(all(keybytes(v)==public for v in kids),'clone failed')
            safe_step(kids[0],s)
            need(keybytes(kids[1])==public,'shared state')
            first=keybytes(kids[0])
            safe_step(kids[1],s if control else t)
            need(first==keybytes(kids[0]) and keybytes(e)==public,'mutated clone')
            q['same']=first==keybytes(kids[1])
            if control:need(q['same'],'identical action divergence')
            yield r,q,[[kid,{},bytearray([act]),None] for kid,act in zip(kids,(s,s if control else t))]
def simulate(bundle,data,whole,control=False):
    # Both follow the same frozen student after the forced action. Up to 64 pairs (128 active games).
    work=iter(forks(bundle,data,control));pool=[];guard=bundle[-1]
    while True:
        guard()
        while len(pool)<64:
            p=next(work,None)
            if p is None:break
            pool.append(p)
        if not pool:break
        pending=[];survivors=[]
        for r,q,kids in pool:
            for idx,name in enumerate('ST'):
                if name in q:continue
                kid=kids[idx];e,cache,seq,state=kid
                tick=q['tick']+len(seq)
                if not state:
                    status=local_state(e,tick)
                    if status:
                        after=e.observe()
                        state=kid[3]=dict(local=status,hp_after=int(after[0]),local_at=tick,potions_after=[int(y) for y in after[17:22]])
                if e.done or tick>=4096 or (state and not whole):
                    need(state is not None and tick<=4096,'bad terminal')
                    out=dict(**state,stop=tick,actions=seq.hex(),action_sha=digest(bytes(seq)))
                    if whole:
                        ep=e.episode()
                        w,cut=a.outcome(e.done,ep['won'],tick)
                        acts=bytes.fromhex(r['actions'])[:q['tick']]+bytes(seq)
                        need(ep['seed']==r['seed'] and ep['steps']==tick and bytes(ep['actions'])==acts and ep['ascension']==10 and not ep['final_act'],'child trace')
                        out.update(won=w,cut=cut,floor=ep['floor'],act=ep['act'],potions=ep['potions_used'],trace_sha=digest(acts))
                        if name=='S':out['parent_same']=out['trace_sha']==r['action_sha']
                    q[name]=out
                    kids[idx]=None
                else:pending.append((kid,frame(e,cache)))
            if not ('S' in q and 'T' in q):survivors.append((r,q,kids))
            elif control:
                need(q['S']['actions']==q['T']['actions'] and q['S']['local']==q['T']['local'] and q['S']['hp_after']==q['T']['hp_after'],'equal-action control mismatch')
        pool=survivors
        if pending:
            decide(bundle,[f for kid,f in pending],False)
            for kid,(x,m,k,c) in pending:
                act=c[k][0];safe_step(kid[0],act);kid[2].append(act)
def run_cf(bundle,seeds,rule=None,pilot=False):
    rec=parents(bundle,seeds,rule)
    if pilot and rule is None:
        import copy
        check=copy.deepcopy([dict(r,probes=r['probes'][:1]) for r in rec if r['probes']][:64])
        need(len(check)>=16,'insufficient technical anchors')
        simulate(bundle,check,False,True)
        save(O/'control-actions.json',dict(n=len(check),equal=True,hash=digest(encode(check))),replace=(O/'control-actions.json').exists())
    simulate(bundle,rec,rule is not None)
    for r in rec:
        if rule:need(len(r['probes'])==int(r['hits']>0),'not first hit')
        for q in r['probes']:
            for side in 'ST':
                y=q[side];seq=bytes.fromhex(y['actions'])
                need(seq[0]==q[side.lower()] and digest(seq)==y['action_sha'] and q['tick']+len(seq)==y['stop'],'child mismatch')
    return rec

