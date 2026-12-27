"""Bounded controller. Only child owns ROCm, controller holds locks for its entire lifetime."""
from spec import *
import branches,ledger
from contextlib import closing,ExitStack
import subprocess,threading,traceback,uuid,platform,importlib.metadata
def verify_source():
    need(START['wall']==1798309765 and read(R/'origin.json')['deadline']==1798338565,'original wall clock')
    need(sys.version_info[:2]==(3,12) and Path(sys.executable).resolve()==R.parent/'SpireNet-STS1-19M-633M/.venv19/Scripts/python.exe','Python')
    need(sha(A/'swap_eval_A12.py')=='a3cadfcf11bc5508060c9ed57a4d0d81139e3fea5dcbda7616a7e1df14352565','A1.2 source')
    a.sealed(read(a.BUD))
    need(sha(a.PYD)==sha(R.parent/'SpireNet-STS1-19M-633M/build'/a.PYD.name)=='e37ffcab7aecabf926069a3fa34d5ed3ed4575fe7c557b7c185d3e74620960a8','extension hash')
    need(importlib.metadata.version('torch')==read(a.MAN)['torch'],'ROCm version')
    for k,p in a.WEIGHTS.items():need(sha(p)==W[k] and p.stat().st_size==dict(S=77818648,T=17095650)[k],'wrong weights')
def register():
    need(not REG.exists() and not any(O.iterdir()),'existing run')
    verify_source()
    current=ledger.audit();prior=read(R/'ledger.json')
    need(not current['flags'] and current['files']==prior['files'] and prior['owner_clear'],'ledger changed')
    need(a.free()>=14*2**30 and left()>2400,'disk/time')
    need((L/'tests.txt').read_text('utf8').strip().endswith('OK'),'tests')
    seeds={k:[seed(k,i) for i in range(v[1])] for k,v in CELLS.items()}
    items=sum(seeds.values(),[])
    need(len(items)==12288 and min(np.diff(items))>=1537 and items[-1]<=int(os.environ['A2_PRIVATE_ORIGIN'])+12288*2048-1,'seed cells')
    save(R/'panels.json',seeds)
    reg=dict(version='A2.0',start=START,registered=clock(),remaining_s=left(),weights=W,engine=a.ENGINE,simulator=sha(a.PYD),
        base=sha(a.MAN),a12=sha(A/'registration-A12.json'),platform=platform.platform(),python=sys.version,torch=importlib.metadata.version('torch'),
        numpy=np.__version__,cpu_inference=False,training_steps=0,cells=CELLS,disk=a.free(),
        files={str(p.relative_to(R)):sha(p) for p in [R/n for n in ('protocol.md','origin.json','spec.py','ledger.json','ledger.py','panels.json','branches.py','runner.py','test_a2.py','logs/tests.txt')]})
    save(REG,reg);print(sha(REG),len(items),round(left()))
def sealed(b):
    verify_source()
    reg=read(REG)
    need(b['seal']==sha(REG) and b['start']==reg['start']==START and reg['base']==sha(a.MAN) and reg['a12']==sha(A/'registration-A12.json'),'registration')
    for f,h in reg['files'].items():need(sha(R/f)==h,'modified '+f)
    for p,k in ((PLAN,'plan_hash'),(RULE,'rule_hash')):
        need((p.exists() and k in b and sha(p)==b[k]) or (not p.exists() and k not in b),'stage seal '+k)
def validate_block(data,task):
    stage,i,arm=task
    ids=panel(stage,i)
    need([r['seed'] for r in data]==ids,'mispaired panel')
    if arm in ARMS:a.validate(data,ids,arm,W)
    for r in data:
        seq=bytes.fromhex(r['actions'])
        need(0<len(seq)==r['steps']<=4096 and digest(seq)==r['action_sha'] and r['weights']==W,'parent trace')
        need(r['won'] in (0,1) and r['cut'] in (0,1) and (not r['cut'] or (not r['won'] and r['steps']==4096)),'parent outcome')
        seen=set()
        for q in r.get('probes',[]):
            need(seq[q['tick']]==q['s'] and q['s']!=q['t'],'fork action')
            for k in q['rules']:
                need(k not in seen,'duplicate rule')
                seen.add(k)
            for name in 'ST':
                y=q[name];z=bytes.fromhex(y['actions'])
                need(z[0]==q[name.lower()] and digest(z)==y['action_sha'] and len(z)+q['tick']==y['stop']<=4096,'branch trace')
                if arm=='confirm':
                    need(y['trace_sha']==digest(seq[:q['tick']]+z) and y['won'] in (0,1) and (not y['cut'] or (not y['won'] and y['stop']==4096)),'branch outcome')
        if arm=='confirm':
            rule='C_card@any' if stage=='pilot' else read(RULE)['rule']
            need(len(r['probes'])==int(r['hits']>0) and seen==({rule} if r['hits'] else set()),'confirm rule')
def replay(b):
    plan=read(PLAN) if PLAN.exists() else None
    chain=b['seal'];hist={}
    for task in tasklist(plan):
        k=key(*task);p=O/'chain'/(k+'.json')
        if not p.exists():break
        v=read(p)
        need(v['task']==list(task) and v['prev']==chain and v['hash']==sha(rowsfile(k)),'broken history')
        need(v['plan']==(None if task[0]=='pilot' else b['plan_hash']) and v['rule']==(b['rule_hash'] if task[0]=='final' else None),'stage order')
        validate_block(rows(k),task)
        hist[k]=v;chain=sha(p)
    need(len(hist)==len(list((O/'chain').glob('*.json')))==len(list((O/'blocks').glob('*.jsonl'))),'unexpected partial')
    need(b['progress']==dict(head=chain,count=len(hist)),'boundary')
    return hist
def commit(b,hist,task,data,start):
    k=key(*task)
    validate_block(data,task)
    p=rowsfile(k);write(p,b''.join(encode(x)+b'\n' for x in data))
    v=dict(task=task,prev=b['progress']['head'],hash=sha(p),completed=clock(),seconds=time.monotonic()-start,
        plan=b.get('plan_hash'),rule=b.get('rule_hash'))
    mark=O/'chain'/(k+'.json');save(mark,v)
    hist[k]=v;b['progress']=dict(head=sha(mark),count=len(hist));save(B,b,True)
    print(k,len(hist),round(v['seconds'],2),round(left()),flush=True)
def lock_plan(b,hist):
    need(len(hist)==6 and read(O/'control-actions.json')['equal'],'pilot missing')
    for s,t in zip(rows(key('pilot',0,'SS')),rows(key('pilot',0,'discover')),strict=True):
        need(all(s[k]==t[k] for k in ('seed','actions','won','cut','floor','steps')),'student vs wrapped prefix mismatch')
    for arm in ('TSS','STS','TS'):
        need(sum(x['changed'] for x in rows(key('pilot',0,arm)))>0,'inactive replacement')
    times={v['task'][2]:v['seconds'] for v in hist.values()}
    plan=lock_size(times,left());plan.update(locked=clock(),pilot_chain=b['progress']['head'])
    save(PLAN,plan);b['plan_hash']=sha(PLAN);save(B,b,True)
    print('LOCKED',plan,flush=True)
    return plan
def lock_rule(b,plan):
    data=[x for i in range(plan['local']//128) for x in rows(key('local',i,'discover'))]
    need(len(data)==plan['local'],'discovery incomplete')
    rule=select_rule(data);rule.update(locked=clock(),chain=b['progress']['head'],plan=sha(PLAN))
    save(RULE,rule);b['rule_hash']=sha(RULE);save(B,b,True)
    print('RULE SEALED',b['rule_hash'],flush=True)
def do_tasks(bundle,b,hist,initial):
    torch,native,mask,nets,guard=bundle
    plan=read(PLAN) if PLAN.exists() else None
    while True:
        if plan and not plan['viable']:raise Stop('insufficient_time')
        for task in tasklist(plan):
            k=key(*task)
            if k in hist:continue
            stage,i,arm=task
            guard()
            if stage=='final' and not RULE.exists():lock_rule(b,plan)
            expected=max([v['seconds'] for v in hist.values() if v['task'][2]==arm][-3:]+[60])
            if left()<max(2400 if stage=='pilot' else 600,expected*1.3+180):raise Stop('insufficient_time')
            started=time.monotonic()
            log('attempts.jsonl',task=task,token=b['token'])
            ids=panel(stage,i)
            if arm in ARMS:
                data=a.play(torch,native,mask,nets,arm,ids,guard)
            else:
                rule=(read(RULE)['rule'] if stage=='final' else 'C_card@any') if arm=='confirm' else None
                data=branches.run_cf(bundle,ids,rule,pilot=stage=='pilot')
            torch.cuda.synchronize()
            need(a.fingerprints(nets)==initial,'changed parameters')
            guard();commit(b,hist,task,data,started);del data
        if plan:break
        guard();plan=lock_plan(b,hist)
def worker(token):
    b=read(B);sealed(b)
    need(b['status']=='running' and b['token']==token and token==os.environ['A2_WORKER'],'bad worker token')
    hist=replay(b)
    with closing(a.adl()) as gpu:
        v=a.telemetry(gpu);log('startup.jsonl',**v)
        need(a.health(v,True) and a.free()>=9*2**30 and not reason(),'prelaunch headroom')
    import torch
    from spire1.amd_windows import verify
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    verify(1)
    props=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(8192*2**20/props.total_memory,0)
    done=threading.Event();event=[]
    def guard():
        if event:raise Stop(event[0])
        if left()<=180:raise Stop('timeout')
    a.running=lambda ignored:reason()
    result='complete'
    with closing(a.adl()) as gpu:
        v=a.telemetry(gpu);log('launch.jsonl',**v)
        need(a.health(v) and v['free_mib']>=9842 and v['edge_c']<78 and v['hotspot_c']<95 and a.free()>=9*2**30,'GPU headroom')
        thread=threading.Thread(target=a.observe,args=(torch,b,gpu,done,event),daemon=True)
        thread.start()
        try:
            nets=a.load_nets(torch)
            from spire1.env import native
            from spire1.model import policy_mask
            initial=a.fingerprints(nets)
            bundle=(torch,native,policy_mask,nets,guard)
            with torch.inference_mode():do_tasks(bundle,b,hist,initial)
            guard();a.check_ema(nets);guard()
        except Stop as exc:
            result=str(exc)
            if 'initial' in locals():need(a.fingerprints(nets)==initial,'weights changed')
        finally:
            done.set();thread.join()
    result=reason() or (event[0] if event else result)
    if result=='memory':
        v=a.last_telemetry()
        need(a.health(v) and v['commit_free_mib']<1024,'memory check')
    save(O/('exit-'+token+'.json'),dict(reason=result,token=token,progress=b['progress'],seal=b['seal'],memory_flag=event==['memory'],finish=clock()))


def acquire(stack):
    import msvcrt
    paths={R/'locks'/n for n in ('controller.lock','amd19-gpu0.lock','training.lock')}
    paths.update((A/'locks').glob('*.lock'))
    for root in R.parent.glob('SpireNet-*'):
        if root==R:continue
        paths.update((root/'checkpoints').glob('amd19-gpu0.lock'))
        paths.update((root/'checkpoints').glob('*/training.lock'))
        paths.update((root/'results').glob('*/controller.lock'))
    need(R.parent/'SpireNet-STS1-19M-633M/checkpoints/amd19-gpu0.lock' in paths,'original lock missing')
    for p in sorted(paths):
        f=stack.enter_context(p.open('a+b' if p.parent==R/'locks' else 'r+b'))
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    return sorted(paths)
def ready(seconds):
    stable=None
    with closing(a.adl()) as gpu:
        while left()>2400 and not reason():
            need(a.free()>=9*2**30,'low disk')
            v=a.telemetry(gpu);ok=a.health(v,True)
            log('readiness.jsonl',**v,ok=ok,required=seconds)
            if ok:
                if stable is None:stable=time.monotonic()
                if time.monotonic()-stable>=seconds:return True
            else:stable=None
            time.sleep(.5)
    return False
def control():
    need(REG.exists() and not B.exists() and not any(O.iterdir()),'unregistered or existing budget')
    b=dict(status='preflight',start=START,deadline=read(R/'origin.json')['deadline'],pid=os.getpid(),seal=sha(REG),
        progress=dict(head=sha(REG),count=0),recoveries=[],training_steps=0)
    save(B,b)
    try:
        sealed(b)
        with ExitStack() as stack:
            paths=acquire(stack)
            log('preflight.jsonl',locks=list(map(str,paths)),ram=a.idle(),disk=a.free(),python=sys.version,exe=sys.executable)
            b['status']='waiting_headroom';save(B,b,True)
            print('startup checks; waiting for stable original A1 thresholds',flush=True)
            if not ready(10):
                b['status']=reason() or 'insufficient_time'
                return
            while True:
                sealed(b);a.idle()
                need(not reason() and all(p.is_file() for p in paths),'locks or protection')
                token=uuid.uuid4().hex
                b.update(status='running',token=token)
                save(B,b,True)
                child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(R/'runner.py'),'_worker',token],
                    env=dict(os.environ,A2_WORKER=token),cwd=R)
                log('workers.jsonl',pid=child.pid,token=token)
                code=child.wait();b=read(B)
                need(code==0,'nonzero worker '+str(code))
                end=read(O/('exit-'+token+'.json'))
                sealed(b);hist=replay(b)
                need(end['token']==token and end['seal']==b['seal'] and end['progress']==b['progress'],'wrong exit record')
                b.update(status=end['reason'],last=end);save(B,b,True)
                if not a.memory_ok(b,end,b['progress']) or reason():break
                wait=60*2**len(b['recoveries'])
                if not ready(wait):break
                need(all(p.is_file() for p in paths) and read(O/('exit-'+token+'.json'))==end,'lock or flag changed')
                sealed(b);replay(b)
                b['recoveries'].append(dict(token=token,time=clock(),wait=wait,progress=b['progress']))
            if b['status']=='complete':
                plan=read(PLAN)
                need(plan['viable'] and RULE.exists() and len(hist)==len(list(tasklist(plan))),'incomplete task list')
                b['core_complete']=True
    except BaseException as exc:
        b.update(status='error',error=repr(exc));raise
    finally:
        b.update(finished=clock(),elapsed=elapsed(START));save(B,b,True);print('END',b['status'],round(left()),flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['register']:register()
    elif sys.argv[1:]==['run']:control()
    elif sys.argv[1:2]==['_worker']:worker(sys.argv[2])
    else:raise SystemExit('register or run')

