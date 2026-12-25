"""Offline audit of local metrics and hashes. No model inference."""
import sys,json,hashlib,math,csv,datetime
import numpy as np
from pathlib import Path
out=Path(__file__).resolve().parent
cp=out/'logs'
if not __debug__: raise SystemExit('Verification requires assertions. Remove -O.')
arms=['ctrl','v0','delayed']
def read(p):return json.loads(p.read_bytes())
def rec(p):
 with p.open('rb') as f:
  for l in f:
   assert l.endswith(b'\n')
   yield json.loads(l)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
b=read(out/'budget.json');r=read(out/'report.json')
assert b==r['budget'] and b['status']=='complete' and b['core_complete'] and b['final']==1082298368
assert b['optional']==dict(sync=True,masks=True) and b['finished']<b['end'] and len(b['done'])==30
assert b['end']==1798150629.0420506 and b['start']==1798107609.0420506
assert not list(out.glob('*.partial'))
for name,digest in read(out/'data.json').items():
 assert sha(out/name)==digest,name
meta=read(out/'references.json')
weights=read(out/'weights.json')
for arm in arms:
 assert b['done'][f"train_{arm}_{b['final']}"]==weights[arm]['resume']['sha256']
if len(sys.argv)>1:
 for entry in weights.values():
  for kind in ['policy','resume']:
   w=entry[kind];p=Path(sys.argv[1])/w['file']
   assert p.stat().st_size==w['bytes'] and sha(p)==w['sha256'],p
 print('All six weights match SHA-256.')
groups={}
counts=0
for name,score in r['scores'].items():
 d=read(out/(name+'.json'));m=d['meta'];rows=d['rows']
 a,step,panel=m['label'],m['step'],m['panel']
 first,n={'validation':(89620000,2048),'dev':(62000000,512)}[panel]
 assert name==f'{panel}-{a}-{step}' and m['first']==first and m['n']==n and len(rows)==n
 assert [x['seed'] for x in rows]==list(range(first,first+n))
 assert all(x['won'] in [0,1] and x['truncated'] in [0,1] and x['won']+x['truncated']<=1 and x['act'] in [1,2,3] for x in rows)
 if a in arms:
  assert step in [b['final'],1065021440] and (panel=='dev' or step==b['final'])
  digest=b['done'][f'train_{a}_{step}']
 else:
  k=a if a in ['T','A','P-dev'] else 'F'
  assert step==meta[k]['samples'];digest=meta[k]['sha256']
 assert digest==m['sha256']==b['done'][f"{panel}_{a}_{step if a in arms else b['final']}"]
 def count(k):return sum(x[k] for x in rows)
 assert score==dict(n=n,wins=count('won'),pct=100*count('won')/n,floor=count('floor')/n,cuts=count('truncated'),
  lost_by_act=[sum(not x['won'] and x['act']==j for x in rows) for j in (1,2,3)],boss_reached=count('boss'),
  boss_pass=count('won')/count('boss'),elite2_losses=count('elite2')),name
 groups.setdefault((panel,step if panel=='dev' else 0),{})[a]=rows;counts+=n
assert counts==18432 and len(r['scores'])==18
def paired(left,right):
 n=len(left)
 d=np.array([[x['floor']-y['floor'],100*(x['won']-y['won'])] for x,y in zip(left,right,strict=True)],dtype=float)
 l=int(sum(d[:,1]>0));q=int(sum(d[:,1]<0));n0=l+q
 p=min(1,2*sum(math.comb(n0,i) for i in range(min(l,q)+1))/2**n0)
 rng=np.random.default_rng(1587)
 ci=np.percentile(np.concatenate([d[rng.integers(n,size=(100,n))].mean(axis=1) for _ in range(100)]),[2.5,97.5],axis=0)
 return dict(left_only=l,right_only=q,p_exact=p,win_pp=d[:,1].mean(),floor_delta=d[:,0].mean(),
    win_pp_bootstrap95=list(ci[:,1]),floor_bootstrap95=list(ci[:,0]))
for name,t in r['contrasts'].items():
 kind,step,pair=name.split('-',2)
 x,y=pair.split('_minus_')
 g=groups[(kind,int(step))]
 z=paired(g[x],g[y])
 for k in z:assert np.allclose(z[k],t[k],rtol=0,atol=1.e-10),(name,k)
assert len(r['contrasts'])==19
a1,a2=sorted([r['contrasts']['validation-0-'+a+'_minus_ctrl'] for a in ('v0','delayed')],key=lambda v:v['p_exact'])
assert a1['p_holm']==min(1.,2*a1['p_exact']) and a2['p_holm']==max(a1['p_holm'],a2['p_exact'])
v=groups['validation',0]
extra={a:paired(v[a],v['A']) for a in arms}
assert extra==read(out/'audit.json')['exploratory_vs_A']
print('Verified 18 panels, 18432 episodes, paired tests, bootstrap intervals and Holm adjustment.')
if not cp.is_dir():
 print('Optional logs absent. To verify training metrics, extract triple19-logs.zip beside verify.py.')
 sys.exit(0)
for name,digest in read(out/'logs.json').items():
 assert sha(out/name)==digest,name
rows=[]
for a in arms:
 d=cp/('vlab_tri_'+a)
 tr=list(rec(d/'train.jsonl'));ss=list(rec(d/'amd_sessions.jsonl'))
 assert len(tr)==415 and tr[-1]['steps']==b['final'] and not (d/'KICK_RELEASE').exists()
 assert sum(t['stop']-t['start'] for t in ss)==415
 assert sum(t['trained_rows'] for t in tr)/32296960==r[a]['rows_used']
 assert sum(t['kl_stop'] for t in tr)/415==r[a]['stop_rate']
 assert all(t['kick_factor']==1 and t['mix']=={'10':1.0} and t['physical_cards']==[0] for t in tr)
 hs=list(rec(d/'amd.jsonl'));used=b['seconds']
 total=sum(v for k,v in used.items() if k.startswith('train_'+a+'_'))
 rows.append(dict(arm=a,steps=tr[-1]['steps'],rounds=len(tr),opt=tr[-1]['ema_steps'],sps=32296960/total,
  wall_s=total,used=r[a]['rows_used'],kl=sum(x['kl_stop'] for x in tr),peak=max(x['gpu_peak_mib'] for x in tr),
  gpu=max(x['used_mib'] for x in hs),edge=max(x['edge_c'] for x in hs),hot=max(x['hotspot_c'] for x in hs),
  ram=min(x['ram_free_mib'] for x in hs),commit=min(x['commit_free_mib'] for x in hs),retries=sum(x['retries'] for x in ss)))
 for act in ['1','2','3']:
  def tot(field):return sum(q['critic_audit']['act'+act+'_'+field] for q in tr)
  s=r[a]['acts'][act]
  for k,val in dict(coverage=tot('known')/tot('rows'),positive=tot('positive')/tot('known'),predicted=tot('predicted')/tot('rows'),
    target_gap=tot('target_gap')/tot('rows'),teacher_gap=tot('teacher_gap')/tot('rows'),opposed=tot('opposed')/tot('rows'),
    cosine=tot('dot')/math.sqrt(tot('ce_sq')*tot('kd_sq'))).items():assert abs(s[k]-val)<1e-9
  if a=='delayed':
   for x,y in r[a]['delayed_labels']['by_act'][act].items():
    assert sum(t['episode_acts'][act][x] for t in tr)==y
assert sum(x['episode_used'] for x in tr)==r['delayed']['delayed_labels']['used']
assert rows==read(out/'audit.json')['training']
print('Verified training logs and diagnostics for all three arms.')
