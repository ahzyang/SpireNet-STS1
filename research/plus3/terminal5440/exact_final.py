"""Same locked three-arm A10 panel applied only to the exact terminal policy."""
from exact_dispatch import *
os.umask(0o077)
assert sys.argv[1:]==['--evaluate-once']
lock=exclusive('final.lock')
trainlock=exclusive('exact_training.lock')
controller=exclusive('controller.lock')
check('end')
verify_programs()
assert live('end') and not (RUN/'DRAIN').exists()
assert js(WD/'current.json')['phase'] in ('paused','final_evaluation','hold','complete')
assert js(WD/'PAUSE')['last_step']==LAST
ck=js(RUN/'checkpoint.json')
assert ck['step']==LAST and ck['samples']==TARGET and ck['terminal']
assert js(RUN/'progress.json')['samples']==TARGET
audit=js(WD/'terminal-audit.json')
assert audit['samples']==TARGET and audit['step']==LAST and audit['terminal']
assert all(sha(RUN/k)==v for k,v in audit['hashes'].items())
assert js(main.WD/'current.json')['phase']=='paused'
assert (main.WD/'NO_EVAL').is_file() and not (main.END/'models.json').exists()
d,m=setup('end',LAST)
assert m['arms']==['new','old','teacher'] and m['n']==8192
assert m['samples']==dict(new=TARGET,old=1442779136,teacher=3800085888)
assert m['sha']['new']==audit['hashes'][f'policy-{TARGET}.pt']
def status(phase,**kw):atomic(WD/'current.json',dict(phase=phase,unix=time.time(),step=LAST,samples=TARGET,**kw))
try:
    status('final_evaluation')
    nv.nvmlInit()
    r=panel('end',LAST)
    assert r and r['games']==3*NEND and all(v['n']==NEND for v in r['summary'].values())
    assert len(acknowledged(d,m))==64
    assert r['models']==m['sha'] and r['samples']==TARGET and r['step']==LAST
    logstate('end','complete',step=LAST,samples=TARGET,games=3*NEND)
    status('complete',games=3*NEND)
    print(json.dumps(r),flush=True)
except Exception as ex:
    status('hold',reason=repr(ex))
    raise
