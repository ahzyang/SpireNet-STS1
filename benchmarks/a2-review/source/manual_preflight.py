"""Deliberate one-shot continuation after review of the specific preflight failure.
No model or simulator had started. No loop on errors. Reuse sealed worker and absolute clock.
"""
from runner import *
OLD='1602459cd7e88b30ab97e234114dde554921e43d86c82d7b3e28615a5c7d3bb0'
ERR='8b8a16a55aab52442a95245fa1bea0000175019722aa2483342416a994d951dc'
TRACE=O/'preflight-173240'
def verify_attempt():
    need(sha(B)==OLD and sha(L/'controller.err')==ERR,'only the inspected failure can use this entry')
    need(not TRACE.exists() and not reason() and left()>2400,'existing manual action, DRAIN, disk or time')
    need(not any((L/f).exists() for f in ['attempts.jsonl','amd.jsonl','runtime.jsonl','launch.jsonl']),'GPU work already started')
    b=read(B);sealed(b)
    need(not replay(b) and b['status']=='error' and not b['recoveries'] and b['deadline']==1798338565,'budget or progress')
    need(b['progress']==dict(count=0,head=sha(REG)),'expected before technical batch')
    need(read(L/'startup.jsonl')['commit_free_mib']==13200 and read(L/'workers.jsonl')['token']==b['token'],'failure mismatch')
    return b
def prechecked(token,stable):
    b=read(B);sealed(b)
    need(token==b['token']==os.environ.get('A2_WORKER') and b['status']=='waiting_worker_headroom','worker binding')
    need(sha(Path(__file__))==b['manual'][0]['driver'] and sha(TRACE/'budget.json')==OLD,'recovery seal')
    if not ready(stable):
        save(O/('exit-'+token+'.json'),dict(token=token,reason=reason() or 'insufficient_time',progress=b['progress'],
             seal=b['seal'],memory_flag=False,finish=clock()))
        return
    b['status']='running';save(B,b,True)
    worker(token)
def reviewed():
    b=verify_attempt()
    with ExitStack() as stack:
        paths=acquire(stack)
        ram=a.idle()
        need(a.free()>=9*2**30 and left()>2400 and not reason(),'initial')
        verify_attempt()
        for p in [B,*L.glob('controller.*'),L/'startup.jsonl',L/'readiness.jsonl',L/'preflight.jsonl',L/'workers.jsonl']:
            write(TRACE/p.name,p.read_bytes())
        need(sha(TRACE/'budget.json')==OLD,'immutable history')
        rec=dict(previous=OLD,driver=sha(Path(__file__)),reviewed=clock(),commit_free_mib=13200,
                 note='One pre-inference continuation. Worker residency included in stability test. Same original sealed evaluator, same deadlines and no reset.')
        save(TRACE/'manual.json',rec)
        b.update(manual=[rec],pid=os.getpid(),previous_error=b.pop('error'),previous_end=b.pop('finished'),previous_elapsed=b.pop('elapsed'))
        log('preflight.jsonl',locks=list(map(str,paths)),ram=ram,disk=a.free(),python=sys.version,exe=sys.executable,resume=OLD)
        try:
            while True:
                need(all(p.is_file() for p in paths) and not reason(),'lock or protection')
                sealed(b)
                token=uuid.uuid4().hex;stable=60*2**max(0,len(b['recoveries'])-1)
                b.update(status='waiting_worker_headroom',token=token);save(B,b,True)
                print('manual dispatch, stable worker precheck',stable,'seconds, left',round(left()),flush=True)
                child=subprocess.Popen([sys.executable,'-B','-X','utf8','-u',str(Path(__file__)),'resident',token,str(stable)],
                    cwd=R,env=dict(os.environ,A2_WORKER=token))
                log('workers.jsonl',pid=child.pid,token=token)
                code=child.wait();b=read(B)
                need(code==0,'nonzero worker '+str(code))
                end=read(O/('exit-'+token+'.json'))
                sealed(b);hist=replay(b)
                need(end['token']==token and end['seal']==b['seal'] and end['progress']==b['progress'],'exit identity')
                b.update(status=end['reason'],last=end);save(B,b,True)
                if not a.memory_ok(b,end,b['progress']) or reason():break
                # Sole automatic recovery case: the original, token-bound, 30s running memory event.
                wait=60*2**len(b['recoveries'])
                if not ready(wait):break
                need(all(p.is_file() for p in paths) and read(O/('exit-'+token+'.json'))==end,'lock or flag changed')
                a.idle();sealed(b);replay(b)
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
    if sys.argv[1:]==['check']:print(verify_attempt()['progress'],left())
    elif sys.argv[1:]==['manual',OLD]:reviewed()
    elif sys.argv[1:2]==['resident']:prechecked(sys.argv[2],int(sys.argv[3]))
    else:raise SystemExit('not a general resume command')

