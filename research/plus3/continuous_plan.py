"""Two independent development panels and verified identities for the Plus3 continuation of the R12 training line."""
from pathlib import Path
import os,json,time,hashlib
ROOT=Path(__file__).resolve().parent
RUN=ROOT/'continuous'
WD=ROOT/'continuous_ctl'
MON=ROOT/'continuous_dev'
END=ROOT/'continuous_a10'
OR=ROOT/'origin'
MIG=json.loads((OR/'migration.json').read_bytes())
CUT=json.loads((OR/'handoff.json').read_bytes())
BASE=MIG['step']
E0=MIG['ema']
PREVIOUS='4a00eb78d4d444bd79a8472693f077ce09b369ea3bb5deeb3757efa0e1dec363'
BRIDGE=OR/'policy.pt'
BRIDGE_SHA=CUT['policy_sha']
PRIOR_LOOKS=CUT['prior_looks']
ROWS=77824
EVERY=386
BATCH=128
NDEV=2048
NEND=8192
ARM=('new','old','teacher')
OLD=ROOT/'fast_r12/policy-1442779136.pt'
SRC=OR/'plus3.pt'
T=ROOT/'weights/teacher-3800085888.pt'
REF={'old':'ffe57ad298881dbb78d6e45f9166b5b6db16b71656ab86c3eec4e3a10ddfe43d','teacher':'72f22c6c94043cb6c13eb9f35e640f49895cc6d462b850fe7c8c64cb233dcf9e'}
REF['bridge']=BRIDGE_SHA
SOURCE=MIG['sha']
ENGINE='f45634933959aa2c8159cf4a7366190fbed3f8d2'
EXT='c9844787403dd71b6c040ef08cf8197bd0dcec039303d659dc696928191fc8ea'
def js(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def atomic(p,x,exclusive=False):
    q=p.with_name(p.name+('.%d.partial'%os.getpid()))
    q.write_text(json.dumps(x,allow_nan=False,sort_keys=True)+'\n')
    if exclusive:
        os.link(q,p);q.unlink()
    else:q.replace(p)
def band(role):return (716160000000000000,NDEV) if role=='dev' else (720200000000000000,NEND)
def seed(role,i):
    assert role in ('dev','end') and 0<=i<band(role)[1]
    h=hashlib.sha256(('5090x4|A10|after-R12|'+role+'|'+str(i)).encode()).digest()
    return band(role)[0]+4096*i+int.from_bytes(h[:8],'big')%2048
def group(role,i):return [seed(role,j) for j in range(i*BATCH,(i+1)*BATCH)]
def check(role=None,files=True):
    f=WD/'plan.json'
    assert sha(f)==(WD/'plan.sha256').read_text().strip()
    r=js(f)
    assert r['start']==BASE and r['source']==SOURCE and r['reference']==REF and r['old_plan']==PREVIOUS
    if files:
        for name,h in r['assets'].items():assert sha(ROOT/name)==h,name
    if role:
        d=MON if role=='dev' else END
        assert sha(d/'seeds.txt')==r[role]['seed_sha']
        assert list(map(int,(d/'seeds.txt').read_text().splitlines()))==[seed(role,i) for i in range(band(role)[1])]
    return r
PROGRAMS=['continuous_'+s+'.py' for s in ('eval','worker','monitor','audit','dispatch','final')]
def freeze():
    os.umask(0o077)
    assert not any(p.exists() for p in (WD,RUN,END,MON))
    assert sha(OR/'original.plan.json')==PREVIOUS and sha(SRC)==SOURCE and sha(BRIDGE)==BRIDGE_SHA
    prev=js(OR/'original.plan.json')
    assert BASE==CUT['step'] and BASE*ROWS==CUT['samples'] and E0==CUT['ema'] and MIG['source']==CUT['resume_sha']
    assert sha(T)==REF['teacher'] and sha(OLD)==REF['old'] and sha(OR/'resume.pt')==CUT['resume_sha']
    for file,h in prev['assets'].items():
        if file.startswith(('spire1/','build/')) or file in ('run.sh','share_r12.py','split_actor.py','eval_guard_shared.py','guard_shared.py'):
            assert sha(ROOT/file)==h,file
    assert sha(OR/'dev.txt')==prev['dev']['seed_sha'] and sha(OR/'end.txt')==prev['end']['seed_sha']
    assert not CUT['previous_eval_started'] and CUT['no_eval_on_handoff']
    files=['training_limits.py','continuous_plan.py','continuous_control.py','train_continuous.py','guard_shared.py','eval_guard_shared.py','run.sh','share_r12.py','split_actor.py','readback.py','loop_bridge.py',
           'origin/migration.json','origin/handoff.json','origin/original.plan.json','build/sts_env.cpython-310-x86_64-linux-gnu.so','build/_solo_lengths.cpython-310-x86_64-linux-gnu.so']
    files+=sorted(str(f.relative_to(ROOT)) for f in (ROOT/'spire1').glob('*.py'))
    plan=dict(prev,old_plan=PREVIOUS,start=BASE,samples=BASE*ROWS,source=SOURCE,reference=REF,created=time.time(),physical=[2,3,4,5],actor_share=.40,five_share=.28,
        gpu_limits_mib=[3584,3200,3712,3584],min_free_start=6712,min_free_running=1152,migration=MIG,checkpoint_before_expansion=CUT,prior_looks=PRIOR_LOOKS,architecture='19m-plus3. Shared 3-pass legal combat attention + target pair + build/route choice memory. Zero output initialization. Same single AdamW LR; existing 0.12 battle-outcome auxiliary.',
        tracking='Separate pre-expansion student reference on dev only. R12 and teacher retained. Check first and every fourth archive from migration. Continue alpha sequence from previous looks. Exploratory; manual pause only.',
        assets={f:sha(ROOT/f) for f in files})
    for d in (WD,MON,END):d.mkdir()
    for role,d in [('dev',MON),('end',END)]:
        (d/'seeds.txt').write_bytes((OR/(role+'.txt')).read_bytes())
    atomic(WD/'plan.json',plan,True)
    (WD/'plan.sha256').write_text(sha(WD/'plan.json')+'\n')
    check('dev');check('end')
    r=dict(plan_sha=sha(WD/'plan.json'),assets={name:sha(ROOT/name) for name in PROGRAMS})
    atomic(WD/'monitor.ready',r,True)
    print('PLAN',r['plan_sha'],sha(WD/'monitor.ready'),BASE,E0)
if __name__=='__main__':freeze()
