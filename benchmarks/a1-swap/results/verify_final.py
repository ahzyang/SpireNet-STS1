import sys;from pathlib import Path;sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import swap_eval_A12 as s
import csv,numpy as np,math,datetime,statistics
from pathlib import Path
o=s.OUT;b=s.read(s.BUD);s.sealed(b)
r=s.read(o/'report.json');plan=s.read(s.PLAN)
assert b['status']=='complete' and not r['missing'] and b['progress']==r['commit']
prev=b['seal'];count=0;wide=list(csv.DictReader((o/'paired.csv').open()))
assert len(wide)==8192
for task in s.schedule(plan):
 mark=s.stamp_path(task);q=s.read(mark)
 assert q['prev']==prev and q['hash']==s.sha(s.block_path(task)) and q['task']==list(task)
 prev=s.sha(mark);count+=1
 stage,i,a=task
 rows=s.block(task)
 if stage=='pilot':
  if a.startswith('all'):s.match(s.block((stage,i,a[-1]*2)),rows)
 else:
  for z,x in zip(rows,wide[128*i:128*(i+1)],strict=True):
   assert str(z['seed'])==x['seed'] and all(str(z[c])==x[a+'_'+c] for c in ['won','floor','cut','act','steps','action_sha'])
assert count==280 and prev==b['progress']['head']
print(count,prev,r['repeats'],r['artifacts'])
ss,tt,ts,st=[np.array([int(x[a+'_won']) for x in wide]) for a in s.CORE]
for k,d in [('TT-SS',tt-ss),('TS-ST',ts-st),('TS-SS',ts-ss),('ST-SS',st-ss),('TT-TS',tt-ts),('TT-ST',tt-st)]:
 n=int(np.count_nonzero(d));u=int((d>0).sum())
 p=min(1,2*sum(math.comb(n,i) for i in range(min(u,n-u)+1))/2**n)
 q=r['core']['pairs'][k]
 assert q['left']==u and q['right']==n-u and p==q['p'] and d.mean()*100==q['pp']
print('interaction',100*(tt-ts-st+ss).mean(),math.erfc(abs((tt-ts-st+ss).mean())/((tt-ts-st+ss).std(ddof=1)*math.sqrt(2/8192))))
for l in [1,32]:
 d=ts-st
 if l==32:d=sum(np.roll(d,-i) for i in range(32))
 rng=np.random.default_rng(581903)
 est=np.concatenate([d[rng.integers(8192,size=(50,8192//l))].sum(1) for _ in range(400)])
 ci=np.quantile(est*100/8192,[.025,.975]);print('D',ci)
 assert np.allclose(ci,r['core']['pairs']['TS-ST']['ci' if l==1 else 'circular32'])
for a,v in r['arms'].items():
 t=v['totals'];q=v['boss'];print(a,t['won'],*[t[f'act{i}_failed'] for i in range(1,4)],q['act3_reached'],q['act3_passed']/q['act3_reached'],*[round(t[k]/8192,3) for k in ['hp_loss','elite','rest','smith','potions','discard']])
v=[s.json.loads(z) for z in (s.LOG/'amd.jsonl').read_bytes().splitlines()]
print(len(v),'gpu avg',statistics.mean(x['gpu_pct'] for x in v),'min ram time',datetime.datetime.fromtimestamp(min(v,key=lambda x:x['ram_free_mib'])['time']),sum(x['ram_free_mib']<1024 for x in v))
print('minutes',sum(t for a,t in r['phase_seconds'].items() if a.startswith('formal'))/60)


