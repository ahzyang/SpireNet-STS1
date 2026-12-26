"""A1 paired, seed-level analysis. No environment or model imports."""
import math
from collections import Counter
from itertools import combinations, product
import numpy as np

CORE = ('SS','TT','TS','ST')
EXTRA = ('TSS','STS','TST','STT','G','M')
PILOT = CORE + EXTRA + ('allS','allT')

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def exact(b,c):
    n = b+c
    if not n: return 1.
    term = total = 1
    for i in range(1,min(b,c)+1):
        term = term*(n-i+1)//i
        total += term
    return min(1.,2*total/(1<<n))

def holm(rows):
    ordered = sorted(rows,key=lambda r: 1 if r['p'] is None else r['p'])
    prev=0.
    for i,r in enumerate(ordered):
        if r['p'] is None:
            r['holm']=None
        else:
            prev=max(prev,min(1.,(len(rows)-i)*r['p']))
            r['holm']=prev

def validate(rows,seeds,arm,weights):
    need(len(rows)==len(seeds)==len(set(seeds)) and [r['seed'] for r in rows]==list(seeds),'seed order/duplicates')
    for r in rows:
        need(r['arm']==arm and r['weights']==weights and r['won'] in (0,1) and r['cut'] in (0,1)
             and not (r['won'] and r['cut']) and r['steps']==r['hit']+r['miss']
             and 0<r['steps']<=4096 and (not r['cut'] or r['steps']==4096),'episode integrity')

def bootstrap(x, reps=20000, block=1):
    # Sample complete rows. Prefix sums avoid materializing replicated game histories.
    n=len(x)
    need(n%block==0,'non-integral circular blocks')
    rng=np.random.Generator(np.random.PCG64(581903))
    if block!=1:
        prefix=np.vstack([np.zeros(x.shape[1]),np.cumsum(np.vstack([x,x[:block-1]]),axis=0)])
        x=prefix[block:]-prefix[:-block]
    means=[]
    for i in range(0,reps,64):
        idx=rng.integers(n,size=(min(64,reps-i),n//block))
        means.append(np.stack([col[idx].sum(1)/n for col in x.T],axis=1))
    return np.vstack(means)

def analyze(panels,extra=False,reps=20000):
    arms=CORE+(EXTRA if extra else ())
    n=len(panels['SS'])
    for a in arms:
        need([r['seed'] for r in panels[a]]==[r['seed'] for r in panels['SS']],'unaligned')
    need(len(set(r['seed'] for r in panels['SS']))==n,'duplicate seed')
    x=np.array([[[r[key] for a in arms for r in [panels[a][i]]] for key in ('won','floor','cut')] for i in range(n)],float)
    w=x[:,0]; k=len(arms)
    bs=[bootstrap(x.reshape(n,-1),reps,l).reshape(reps,3,k) for l in (1,32)]
    vec=dict(zip(arms,np.eye(k)))
    pairs={}; effects={}
    def stat(v):
        y=w@v
        err=float(y.std(ddof=1)/math.sqrt(n))
        d={'pp':float(y.mean()*100),'p':math.erfc(abs(y.mean())/(math.sqrt(2)*err)) if err else None}
        for label,m in zip(('ci','circular32'),bs):
            low,high=np.quantile((m@v),[.025,.975],axis=0)
            d[label]=[float(low[0]*100),float(high[0]*100)]
            d[label+'_floor']=[float(low[1]),float(high[1])]
        d.update(floor=float((x[:,1]@v).mean()),cut_pp=float((x[:,2]@v).mean()*100))
        return d
    def compare(a,b):
        key=a+'-'+b
        if key in pairs:return pairs[key]
        row=stat(vec[a]-vec[b]); l=w[:,arms.index(a)];r=w[:,arms.index(b)]
        u,v=int((l>r).sum()),int((r>l).sum())
        row.update(left=u,right=v,both=int((l*r).sum()),neither=int(((1-l)*(1-r)).sum()),p=exact(u,v),
                   cuts=int(round(row['cut_pp']*n/100)))
        pairs[key]=row
        return row
    g=compare('TT','SS'); d=compare('TS','ST')
    a,b,c,e=[compare(*z) for z in [('TS','SS'),('TT','ST'),('ST','SS'),('TT','TS')]]
    ss,tt,ts,st=map(vec.get,CORE)
    effects['I']=stat(tt-ts-st+ss)
    holm([a,b,c,e,effects['I']])
    effects['combat']=stat((tt-ss+ts-st)/2)
    effects['outside']=stat((tt-ss-ts+st)/2)
    def sig(q,adjust=False):
        p=q.get('holm') if adjust else q['p']
        return p is not None and p<.05 and (q['ci'][0]>0 or q['ci'][1]<0)
    gate1=sig(g) and g['pp']>0
    gate2=gate1 and sig(d) and abs(d['pp'])>=1
    inter=effects['I']
    hetero=a['pp']*b['pp']<0 or c['pp']*e['pp']<0 or (sig(inter,True) and abs(inter['pp'])>=1)
    label='暂无法区分'
    why='教师优势未通过前置检验' if not gate1 else '主导方向未识别'
    if gate2:
        first,other=(a,b) if d['pp']>0 else (c,e)
        why='简单效应或截断限制未满足'
        if hetero:
            label='存在明显交互' if sig(inter,True) and abs(inter['pp'])>=1 else '暂无法区分'
            why='搭档效应反号或交互显著，优先分析策略配合'
        elif sig(first,True) and first['ci'][0]>0 and other['pp']>=0 and first['cut_pp']<=.5 and other['cut_pp']>=-.5:
            label='战斗优先' if d['pp']>0 else '战斗外优先'
            why='层级、简单效应和截断检查通过'
    elif gate1 and a['pp']>0 and c['pp']>0:
        why+='，两种单替换点估计均改善，列为共同探索候选'
    elif gate1 and a['pp']<=0 and c['pp']<=0:
        why+='，优先检查协同、分布变化与接口一致性'
    if extra:
        cube={'SSS':'SS','TTT':'TT','TTS':'TS','SST':'ST',**{a:a for a in EXTRA[:4]}}
        for j in (1,2,3):
            for group in combinations(range(3),j):
                v=sum(vec[a]*math.prod(1 if z[i]=='T' else -1 for i in group) for z,a in cube.items())/(2**(3-j))
                effects[''.join('CPN'[i] for i in group)]=stat(v)
        holm([compare(l,r) for l,r in [('TSS','SS'),('STS','SS'),('TST','ST'),('STT','ST'),('G','SS'),('M','SS')]])
        compare('ST','G');compare('ST','M')
        for j in range(3):
            for z in cube:
                if z[j]=='S':compare(cube[z[:j]+'T'+z[j+1:]],cube[z])
    return dict(n=n,label=label,reason=why,prerequisite=gate1,primary=gate2,heterogeneity=hetero,pairs=pairs,effects=effects)

def describe(rows):
    n=len(rows); sums=Counter(); bosses=Counter(); zones=Counter()
    for r in rows:
        sums.update({k:r[k] for k in ('won','cut','floor','steps','hit','miss','raw','semantic','assigned','changed','elite','hp_loss','rest','smith','potions','discard')})
        for i in range(1,4):
            sums[f'act{i}_entered']+=int(r['act']>=i)
            sums[f'act{i}_failed']+=int(r['act']==i and not r['won'])
        bosses.update(r['boss']); zones.update(r['zones'])
    return dict(n=n,win_pct=100*sums['won']/n,mean_floor=sums['floor']/n,totals=dict(sums),boss=dict(bosses),
                zones=dict(zones),rates={k:(sums[k]/sums['steps'] if k=='assigned' or rows[0]['arm'] not in ('SS','TT') else None)
                                         for k in ('raw','semantic','assigned','changed')})

