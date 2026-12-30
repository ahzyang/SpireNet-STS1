"""Clean transfer fence: save the current round once, do not run the end panel during migration."""
from loop_bridge import *
import fcntl,shutil,subprocess
def check_before():
    assert os.uname().nodename=='capios-Rack-Server'
    assert sha(OR/'original.plan.json')==sha(PREV_CTL/'plan.json')==PREV_PLAN
    plan=js(OR/'original.plan.json')
    for f,h in plan['assets'].items():
        assert sha(PREV/f)==h
        if f.startswith(('spire1/','build/')) or f in ('run.sh','share_r12.py','split_actor.py','eval_guard_shared.py','guard_shared.py'):assert sha(ROOT/f)==h
    for role,path in [('dev','continuous_dev'),('end','continuous_a10')]:
        assert sha(OR/(role+'.txt'))==sha(PREV/path/'seeds.txt')==plan[role]['seed_sha']
    assert sha(ROOT/'fast_r12/policy-1442779136.pt')==OLD and sha(ROOT/'weights/teacher-3800085888.pt')==TEACHER
    for f in ROOT.glob('*.py'):compile(f.read_text(),str(f),'exec')
    assert shutil.disk_usage(ROOT).free>40*1024**3
    assert not any((ROOT/p).exists() for p in ['continuous_ctl','continuous','continuous_dev','continuous_a10','origin/handoff.json','origin/plus3.pt'])
    assert not any((PREV_CTL/f).exists() for f in ('NO_EVAL','PAUSE','driver.exit'))
    assert not (PREV/'continuous_a10'/'models.json').exists() and not (PREV_RUN/'DRAIN').exists()
    state=js(PREV_CTL/'current.json');gpu=js(PREV_RUN/'health.json')
    assert state['phase']=='training' and not gpu['stop'] and gpu['physical']==[2,3,4,5] and time.time()-gpu['unix']<5
    assert js(PREV_CTL/'eval_status.json')['phase']=='idle'
    assert all((Path('/proc')/str(k['pid'])).is_dir() for k in [gpu,state])
    row=js(PREV_RUN/'progress.json')
    assert time.time()-row['unix']<45 and row['step']>BASE_REF+60*386
    print('old job ready for handoff',state['pid'],gpu['pid'],row['step'],row['samples'],flush=True)
    return row
def request():
    r=check_before()
    flag=dict(unix=time.time(),reason='user requested Plus with loop depth 3; transfer training only',destination=str(ROOT),old_step=r['step'])
    save_json(PREV_CTL/'NO_EVAL',flag)
    save_json(PREV_CTL/'PAUSE',flag)
    print('waiting for final complete update; no end panel for transition',flush=True)
def collect():
    assert js(PREV_CTL/'NO_EVAL')['destination']==js(PREV_CTL/'PAUSE')['destination']==str(ROOT)
    for _ in range(360):
        if (PREV_CTL/'driver.exit').is_file() and (PREV_CTL/'driver.exit').read_text().strip():break
        time.sleep(.5)
    assert (PREV_CTL/'driver.exit').read_text().strip()=='0' and js(PREV_CTL/'current.json')['phase']=='paused'
    final=js(PREV_RUN/'checkpoint.json')
    row=js(PREV_RUN/'progress.json')
    assert final['terminal'] and final['step']==row['step'] and final['samples']==row['samples'] and row['ema_steps']==final['ema_steps']
    assert not (PREV_RUN/'DRAIN').exists() and not (PREV/'continuous_a10'/'models.json').exists()
    latest=PREV_RUN/'latest.pt';policy=PREV_RUN/f"policy-{row['samples']}.pt"
    assert policy.is_file() and (PREV_RUN/f"resume-{row['samples']}.pt").is_file()
    for src,dst in ((latest,OR/'resume.pt'),(policy,OR/'policy.pt')):
        if not dst.exists():shutil.copyfile(src,dst)
        assert sha(src)==sha(dst)
    hist=js(PREV/'continuous_dev'/'history.json')
    assert hist[-1]['look']==len(hist)
    h=dict(step=row['step'],samples=row['samples'],ema=row['ema_steps'],episodes=row['episodes'],source=str(latest),unix=time.time(),
           resume_sha=sha(latest),policy_sha=sha(policy),prior_looks=len(hist),prior_archives=(row['step']-BASE_REF)//386,
           previous_eval_started=False,no_eval_on_handoff=True,old_launch=js(PREV_CTL/'current.json'))
    save_json(OR/'handoff.json',h)
    print('verified source',h)
if __name__=='__main__':
    os.umask(0o077)
    lock=(ROOT/'transfer.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if sys.argv[1:]==['--check']:check_before()
    elif sys.argv[1:]==['--transfer']:request();collect()
    elif sys.argv[1:]==['--finish']:collect()
    else:raise SystemExit('use --check or --transfer')
