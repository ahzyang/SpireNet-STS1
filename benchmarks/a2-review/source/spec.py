"""A2 frozen diagnosis. File paths and a single monotone wall budget."""
import sys,os,time,json,hashlib,math
from pathlib import Path
from collections import Counter,defaultdict
sys.dont_write_bytecode=True
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='2'
R=Path(__file__).resolve().parent
A=R.parent/'SpireNet-A1'
if not A.exists():
    A=R.parents[1]/'a1-swap'
    sys.path.append(str(R.parents[2]))
sys.path.insert(0,str(A))
import swap_eval_A12 as a
from swap_eval_A12 import need,save,read,sha,encode,write,clock,digest,elapsed,log,Stop,W
import numpy as np
O=R/'results'
L=R/'logs'
a.OUT=O
a.LOG=L
B=O/'budget.json'
PLAN=O/'locked_plan.json'
REG=R/'registration.json'
RULE=O/'locked_rule.json'
START=read(R/'origin.json')['start']
ARMS=('SS','TSS','STS','TS')
# Population prefixes do not depend on model outcomes.
CELLS={'pilot':(0,256),'swap':(256,4096),'local':(4352,4096),'final':(8448,3840)}
def seed(stage,i):
    start,size=CELLS[stage]
    need(0<=i<size,'outside reserved panel')
    j=int.from_bytes(hashlib.sha256(f'A2|{stage}|{i}'.encode('ascii')).digest()[:4],'big')%512
    return int(os.environ['A2_PRIVATE_ORIGIN'])+2048*(start+i)+j
def panel(stage,i):return [seed(stage,k) for k in range(i*128,i*128+128)]
def key(phase,i,arm):return f'{phase}-{i:03}-{arm}'
def rowsfile(k):return O/'blocks'/(k+'.jsonl')
def rows(k):
    with rowsfile(k).open('rb') as f:return [json.loads(line) for line in f]
def left():return 28800-elapsed(START)
def reason():
    if (R/'DRAIN').exists():return 'manual'
    if a.free()<2*2**30:return 'disk'
    if left()<=180:return 'timeout'
def tasklist(plan=None):
    for arm in ARMS:yield 'pilot',0,arm
    yield 'pilot',0,'discover'
    yield 'pilot',1,'confirm'
    if plan:
        for i in range(plan['swap']//128):
            for arm in a.rotate(ARMS,i):yield 'swap',i,arm
        for i in range(plan['local']//128):yield 'local',i,'discover'
        for i in range(plan['final']//128):yield 'final',i,'confirm'
def lock_size(times,remaining):
    # Startup is part of the clock. Estimate per 128 parent seeds. Include 25% overhead.
    costs={p:max(f,1.25*x) for p,f,x in [
        ('swap',240.,sum(times[k] for k in ARMS)),('local',90.,times['discover']),('final',95.,times['confirm'])]}
    available=max(0.,remaining-2400.)
    # Reserve relative shares, including final. Conversion of excess to other stages uses timing only.
    goal={'swap':150,'local':60,'final':155}
    n={p:min(CELLS[p][1]//128,int(available*g/sum(goal.values())/costs[p])) for p,g in goal.items()}
    if min(n.values())>=1:
        slack=available-sum(n[p]*costs[p] for p in n)
        for p in ('final','local','swap'):
            add=min(CELLS[p][1]//128-n[p],int(slack/costs[p]))
            n[p]+=add;slack-=add*costs[p]
    return dict(times=times,projected_s=costs,remaining=remaining,planned_cost=sum(n[p]*costs[p] for p in n),
        viable=bool(min(n.values())>=1),**{k:v*128 for k,v in n.items()})
def is_p(aid):return 50<=aid<=79
def item(x,i):
    if i<50:return ('card',x[1253+6*(i//5):1259+6*(i//5)].tobytes(),int(x[1697+33+i//5]),i%5)
    if i<75:return ('use',int(x[17+(i-50)//5]),(i-50)%5)
    if i<80:return ('drop',int(x[17+i-75]))
    return ('other',i)
def kind(x,s,t):
    if s==t or not x[7]:return None
    l,r=item(x,s),item(x,t)
    if l==r:return None
    if is_p(s) or is_p(t):
        if 'drop' in (l[0],r[0]):return 'P_drop'
        if is_p(s) and is_p(t):return 'P_both'
        return 'P_Suse' if is_p(s) else 'P_Tuse'
    if max(s,t)>=81:return 'C_select'
    if 80 in (s,t):return 'C_Send' if s==80 else 'C_Tend'
    if l[:-1]==r[:-1]:return 'C_target'
    return 'C_card'
def contexts(x):
    room={4:'elite',5:'monster',7:'boss'}.get(int(x[8]),'other')
    act=int(x[4])
    flags=['any',room,'a'+str(act)]
    if x[0]*2<=x[1]:flags.append('low')
    return flags
def candidate_rules(x,cat):
    return [cat+'@'+t for t in contexts(x)]
def select_rule(data):
    # Each row is one parent, with first occurrence per rule.
    acc=defaultdict(Counter)
    for r in data:
        seen=set()
        for q in r['probes']:
            for k in q['rules']:
                need(k not in seen,'duplicate parent within rule')
                seen.add(k)
                v=acc[k];v['hits']+=1
                if q['same']:v['same']+=1;continue
                s,t=[q[j]['local'] for j in 'ST']
                if s not in ('pass','death') or t not in ('pass','death'):v['invalid']+=1;continue
                v['valid']+=1
                v['T']+=int(t=='pass' and s=='death')
                v['S']+=int(t=='death' and s=='pass')
    # Transparent coverage-weighted net gain, discount sparse differences. Allow either direction.
    choice=[]
    for k,v in sorted(acc.items()):
        d=v['T']-v['S'];m=v['T']+v['S']
        v['score']=abs(d)-math.sqrt(m)
        if v['valid']>=min(64,max(12,len(data)//8)) and m>=4 and d:
            choice.append((v['score'],abs(d),v['valid'],k))
    if choice:
        _,_,_,k=max(choice)
        pref='T' if acc[k]['T']>acc[k]['S'] else 'S'
    else:k,pref='C_card@any','undirected'
    return dict(rule=k,direction=pref,descriptive_fallback=not choice,n=len(data),discovery=acc)

