"""GPU validation helpers shared by ongoing diagnostics and the one post-pause comparison."""
from exact_plan import *
import math,csv,sys
from collections import Counter
def verify_programs():
    f=WD/'monitor.ready'
    r=js(f)
    assert r['plan_sha']==sha(WD/'plan.json')==(WD/'plan.sha256').read_text().strip()
    for p,h in r['assets'].items(): assert sha(ROOT/p)==h,p
    return sha(f)
def active():
    p=int(os.environ.get('SPIRE_PARENT_PID','0'))
    return p>1 and (Path('/proc')/str(p)).exists() and not (WD/'PAUSE').exists() and not (RUN/'DRAIN').exists() and js(RUN/'health.json')['pid']==p and not js(RUN/'health.json')['stop']
def case(role,step):
    assert role in ('dev','end')
    if role=='end':
        assert (WD/'PAUSE').exists() and js(RUN/'checkpoint.json')['terminal'] and step==js(RUN/'checkpoint.json')['step']
        return END
    if step==BASE:return MON/'reference'
    i,r=divmod(step-BASE,EVERY)
    assert i>0 and r==0 and (i==1 or i%4==0)
    return MON/('archive-%06d'%i)
def setup(role,step):
    d=case(role,step)
    d.mkdir(exist_ok=True)
    (d/'blocks').mkdir(exist_ok=True)
    roles=ARM if role=='end' else (('old','teacher','bridge') if step==BASE else ('new',))
    files=dict(new=RUN/f'policy-{samples_at(step)}.pt',old=OLD,teacher=T,bridge=BRIDGE)
    steps=dict(new=samples_at(step),old=1442779136,teacher=3800085888,bridge=BASE*ROWS)
    digests={a:sha(files[a]) for a in roles}
    for a in ('old','teacher','bridge'):
        if a in roles:assert digests[a]==REF[a]
    if 'new' in roles:assert (RUN/f'resume-{samples_at(step)}.pt').is_file()
    meta=dict(step=step,role=role,arms=list(roles),files={a:str(files[a].relative_to(ROOT)) for a in roles},
        samples={a:steps[a] for a in roles},sha=digests,protocol_sha=sha(WD/'plan.json'),program_sha=verify_programs(),
        n=band(role)[1],seed_sha=js(WD/'plan.json')[role]['seed_sha'])
    f=d/'models.json'
    if f.exists():assert js(f)==meta
    else:atomic(f,meta,True)
    return d,meta
def result(d,b,arm):return d/'blocks'/('%02d-%s.json'%(b,arm))
def validated(role,d,arm,b,meta):
    x=js(result(d,b,arm))
    assert x['protocol']==meta['protocol_sha'] and x['model_sha']==meta['sha'][arm] and x['block']==b and x['arm']==arm
    assert x['precision']=='FP32' and x['physical'] in (2,3,4,5)
    if role=='end':assert x['physical']==2+b%4
    assert [int(v['seed']) for v in x['episodes']]==group(role,b)
    for v in x['episodes']:
        a=bytes.fromhex(v['actions'])
        assert len(a)==v['steps']<=4096 and max(a)<146 and hashlib.sha256(a).hexdigest()==v['sha']
        assert v['won'] in (0,1) and v['cut'] in (0,1) and (not v['cut'] or (not v['won'] and len(a)==4096))
    return x['episodes']
def exact(b,c):
    n=int(b+c)
    if n==0: return 1.
    t=math.comb(n,min(b,c))
    s=t
    for j in range(min(b,c),0,-1):
        t=t*j//(n-j+1)
        s+=t
    return min(1.,(2*s)/(1<<n))
def wilson(k,n):
    z=1.959963984540054
    mid=(k+.5*z*z)/(n+z*z)
    half=z*math.sqrt(k*(n-k)/n+z*z/4)/(n+z*z)
    return [100*(mid-half),100*(mid+half)]
def diff(l,r,id):
    n=len(l)
    b=sum(x and not y for x,y in zip(l,r))
    c=sum(y and not x for x,y in zip(l,r))
    import numpy as np
    draws=np.random.default_rng(23451227+id).multinomial(n,[b/n,c/n,1-(b+c)/n],size=100000)
    ci=np.quantile(100.*(draws[:,0]-draws[:,1])/n,[.025,.975]).tolist()
    return dict(first_only=b,second_only=c,both_win=sum(l)-b,both_lose=n-sum(l)-c,delta_pp=100*(b-c)/n,
        ci95_pp=ci,exact_mcnemar=exact(b,c))

def analyze(role,step):
    check(role)
    d,m=setup(role,step)
    n=m['n']
    refs=(role=='dev' and step==BASE)
    roles=('old','teacher','bridge') if refs else (ARM+('bridge',) if role=='dev' else ARM)
    rows={}; hashes={}; wins={}; summary={}; comparisons={}
    for arm in roles:
        src,meta=(setup('dev',BASE) if role=='dev' and arm!='new' else (d,m))
        eps=[]
        for b in range(n//BATCH):
            eps+=validated(role,src,arm,b,meta)
            f=result(src,b,arm)
            hashes[str(f.relative_to(ROOT))]=sha(f)
        assert len(eps)==n and len(set(x['seed'] for x in eps))==n
        rows[arm]=eps;wins[arm]=[x['won'] for x in eps]
        c=sum(wins[arm])
        summary[arm]=dict(wins=c,n=n,win_pct=100*c/n,cuts=sum(x['cut'] for x in eps),wilson95=wilson(c,n))
    output=dict(unix=time.time(),role=role,step=step,samples=samples_at(step),protocol=sha(WD/'plan.json'),games=n*len(roles),
        models={a:(REF[a] if a in REF else m['sha'][a]) for a in roles},summary=summary,comparisons=comparisons)
    if not refs:
        for idx,(a,b) in enumerate([('new','old'),('new','teacher'),('old','teacher')]+([('new','bridge')] if role=='dev' else [])):
            comparisons[a+'-'+b]=diff(wins[a],wins[b],idx)
        output['wins_new_old_teacher']=dict(Counter(''.join(str(v) for v in z) for z in zip(*[wins[a] for a in ARM])))
        if role=='end':
            prior=0.
            for j,k in enumerate(sorted(['new-old','new-teacher'],key=lambda k:comparisons[k]['exact_mcnemar'])):
                x=comparisons[k]
                prior=min(1.,max(prior,(2-j)*x['exact_mcnemar']))
                x.update(holm_p=prior,superior=bool(prior<.05 and x['delta_pp']>0))
        else:
            archive=(step-BASE)//EVERY
            j=PRIOR_LOOKS+(1 if archive==1 else archive//4+1)
            v=comparisons['new-teacher']
            alpha=.05/(j*(j+1))
            output.update(archive=archive,look=j,threshold=alpha,point_lead=v['delta_pp']>0,
                adjusted_lead=v['delta_pp']>0 and v['exact_mcnemar']<alpha,exploratory=True)
    f=d/'paired.csv'
    with f.open('w',newline='') as stream:
        writer=csv.writer(stream)
        fields=['won','cut','floor','steps','potions','sha']
        writer.writerow(['id','seed']+[arm+'_'+k for arm in roles for k in fields])
        for i in range(n):writer.writerow([i,str(seed(role,i))]+[rows[arm][i][k] for arm in roles for k in fields])
    output['paired_csv_sha']=sha(f)
    atomic(d/'block_sha.json',hashes)
    atomic(d/'report.json',output,True)
    return output
