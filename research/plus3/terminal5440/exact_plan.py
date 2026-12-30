"""Explicit sample-count amendment. The 8192-seed panel remains a single comparison."""
import os,sys,json,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import continuous_plan as main
from continuous_plan import ROOT,BASE,EVERY,ROWS,BATCH,NDEV,NEND,E0,OR,REF,T,OLD,BRIDGE,ENGINE,EXT,ARM,PRIOR_LOOKS,group,seed,band,js,sha,atomic
assert HERE==ROOT/'terminal5440'
WD=HERE/'ctl'
RUN=HERE/'train'
END=HERE/'a10'
MON=main.MON
START=BASE+72*EVERY
ORIGINAL=START*ROWS
FULL=START+1
LAST=START+2
TARGET=5440000000
SHORT=TARGET-FULL*ROWS
assert (START,ORIGINAL,FULL,SHORT,LAST)==(69900,5439897600,69901,24576,69902)
assert SHORT==96*256==3*8192
PRIOR='55d8ca6241c5db16611cd116d91ef5739f38e92e1d72773894974e4093f78d47'
PROGRAMS=['exact_plan.py','tail.py','tail_audit.py','exact_eval.py','exact_worker.py','exact_dispatch.py','exact_final.py','dev72.py','dev72_worker.py']
def samples_at(step):
    assert step in (START,FULL,LAST)
    return TARGET if step==LAST else step*ROWS
def verify_parent():
    assert sha(main.WD/'plan.json')==PRIOR
    old=main.check('end')
    assert js(main.WD/'NO_EVAL')['target']==TARGET
    assert not (main.END/'models.json').exists() and not (main.END/'blocks').exists()
    assert not (main.RUN/'DRAIN').exists() and not (main.END/'DRAIN').exists()
    assert old['end']['n']==8192 and old['dev']['n']==2048
    assert not main.CUT['previous_eval_started'] and main.CUT['no_eval_on_handoff']
    assert {v for v in (main.MON/'seeds.txt').read_text().splitlines()}.isdisjoint((main.END/'seeds.txt').read_text().splitlines())
    return old
def files():
    return {str((HERE/k).relative_to(ROOT)):sha(HERE/k) for k in PROGRAMS}
def check(role=None):
    old=verify_parent()
    assert sha(WD/'plan.json')==(WD/'plan.sha256').read_text().strip()
    r=js(WD/'plan.json')
    assert r['parent']==PRIOR and r['target']==TARGET and r['rollout_sizes']==[77824,24576]
    assert r['end']==old['end'] and r['reference']==REF and r['programs']==files()
    assert sha(END/'seeds.txt')==old['end']['seed_sha']
    assert (END/'seeds.txt').read_bytes()==(main.END/'seeds.txt').read_bytes()
    assert not (WD/'DRAIN').exists()
    if role is not None:assert role=='end'
    return r
def parent_checkpoint():
    assert js(main.WD/'current.json')['phase']=='paused' and js(main.WD/'PAUSE')['last_step']==START
    old=js(main.RUN/'checkpoint.json')
    assert old['terminal'] and old['step']==START==js(main.RUN/'progress.json')['step'] and old['samples']==ORIGINAL
    ab=js(main.WD/'archive-69900.json');term=js(main.WD/'terminal-audit.json')
    assert ab['step']==term['step']==START and ab['hashes']==term['hashes']
    assert term['terminal'] and term['optimizer_states']==224
    for k,v in term['hashes'].items():assert sha(main.RUN/k)==v
    return term
def seal():
    os.umask(0o077)
    old=verify_parent()
    assert not (WD/'plan.json').exists() and not (END/'models.json').exists()
    assert js(main.RUN/'progress.json')['step']<START
    for p in (WD,RUN,END):p.mkdir(exist_ok=True)
    for k in PROGRAMS:compile((HERE/k).read_text(),k,'exec')
    for k,h in js(main.WD/'monitor.ready')['assets'].items():assert sha(ROOT/k)==h
    with (END/'seeds.txt').open('xb') as f:f.write((main.END/'seeds.txt').read_bytes())
    manifest=dict(parent=PRIOR,created_unix=time.time(),target=TARGET,step=LAST,archive72=ORIGINAL,
        reason='Explicit request to stop exactly at 5440000000 instead of 5439897600. Decision before archive 72.',
        rollout_sizes=[ROWS,SHORT],envs=[304,96],horizon=256,training_group_sizes=[96,208],
        rule='Use terminal policy only. No selection on monitor. No repeated terminal comparisons. One ordinary 8192 panel, never the reserved blind set.',
        inference='GPU FP32 EMA, same engine, masks, greedy evaluation and 128-game blocks, same ordinary seed manifest.',
        dev='Original 2048 panel on archive 72 after training ends under directly acquired leases.',
        terminal='After committing terminal policy, compare it with R12 and teacher on the original reserved 8192 seeds.',
        optimizer='Same AdamW state, PPO, S49, P2, kick 1.5/0.5, four cards 2/3/4/5, gradient share 0.28; last batch of trajectories uses the continuing first 96 environments.',
        counting='Sum actual environment steps. Nominal 77824 rows except last 24576. Padded prediction inputs never stepped or trained.',
        end=old['end'],dev_seed_sha=old['dev']['seed_sha'],reference=REF,programs=files(),final_rule=old['final_rule'],
        old_samples=1442779136,teacher_samples=3800085888,physical=[2,3,4,5])
    atomic(WD/'plan.json',manifest,True)
    digest=sha(WD/'plan.json')
    (WD/'plan.sha256').write_text(digest+'\n')
    atomic(WD/'monitor.ready',dict(plan_sha=digest,assets=files()),True)
    check()
    print('Frozen supplement',digest,'no rollouts or GPU initialization')
if __name__=='__main__':
    assert sys.argv[1:]==['--seal']
    seal()
