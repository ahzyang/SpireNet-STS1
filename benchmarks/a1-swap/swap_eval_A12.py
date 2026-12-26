"""Frozen A1.1. One controller, at most one GPU worker. All model/reset calls in worker."""
import os,sys,math,json,hashlib,time,shutil,threading,ctypes,subprocess,uuid,traceback
from pathlib import Path
from collections import Counter
from contextlib import ExitStack,closing
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from panel_stats import CORE, EXTRA, PILOT, need, validate, describe, analyze
sys.dont_write_bytecode=True
R=Path(__file__).resolve().parent
SRC=R/'snapshot'
sys.path.insert(0,str(SRC))
OUT=R/'results'
LOG=R/'logs'
REG=R/'registration.json'
PLAN=OUT/'locked_plan.json'
BUD=OUT/'budget.json'
MAN=R/'manifest.json'
W={'S':'b371146223fe97b80a9350d3f5e11b8ec6806d9bc6d203cdbd27310821a6edfd','T':'72f22c6c94043cb6c13eb9f35e640f49895cc6d462b850fe7c8c64cb233dcf9e'}
WEIGHTS={'S':R/'inputs/policy-ctrl-1082298368.pt','T':R/'inputs/teacher-3800085888.pt'}
ENGINE='f45634933959aa2c8159cf4a7366190fbed3f8d2'
PYD=SRC/'build/sts_env.cp312-win_amd64.pyd'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(data):return hashlib.sha256(data).hexdigest()
def encode(x):return json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':'),sort_keys=True).encode()
def read(p):return json.loads(p.read_bytes())
def write(p,data,replace=False):
    p.parent.mkdir(exist_ok=True,parents=True)
    need(replace or not p.exists(),'duplicate '+str(p))
    tmp=p.with_name(p.name+'.partial.'+uuid.uuid4().hex)
    with tmp.open('xb') as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    for _ in range(10):
        try:
            if replace:os.replace(tmp,p)
            else:os.link(tmp,p);tmp.unlink()
            return
        except PermissionError:time.sleep(.07)
    raise OSError('commit failed '+str(tmp))
def save(p,x,replace=False):write(p,encode(x),replace)
def log(name,**data):
    with (LOG/name).open('ab') as f:f.write(encode(dict(wall=time.time(),mono=time.monotonic(),**data))+b'\n')
def clock():return dict(wall=time.time(),mono=time.monotonic())
def elapsed(start):
    delta=time.monotonic()-start['mono']
    need(delta>=0,'monotonic reset')
    return max(delta,time.time()-start['wall'])
def remain(b):return 43020-elapsed(b['start'])
def proof():
    m=read(MAN)
    for s,v in m['files'].items():need(sha(R/s)==v,'changed '+s)
    need(sha(PYD)==m['simulator'] and all(sha(WEIGHTS[k])==W[k] for k in W),'asset digest')
    return m
def sealed(b):
    revision=read(R/'registration-A12.json')
    need(revision['prior']==b['seal'] and revision['start']==b['start'] and revision['run_id']==b['run_id'],'version chain')
    for f,h in revision['files'].items():need(sha(R/f)==h,'A1.2 change '+f)
    need(b.get('revision',sha(R/'registration-A12.json'))==sha(R/'registration-A12.json'),'revision seal')
    need(b['seal']==sha(REG) and read(REG)['manifest']==sha(MAN),'seal mismatch')
    need(proof()['run_id']==b['run_id'],'run mismatch')
def sparse(stage,i):
    need(stage in ('pilot','formal') and 0<=i<(256 if stage=='pilot' else 8192),'bad panel index')
    start=1280000000 if stage=='pilot' else 1310000000
    return offset_seed(stage,i,start)
def seeds(stage,i):return [sparse(stage,j) for j in range(i*128,i*128+128)]
def rotate(arms,i):
    j=i%len(arms)
    return arms[j:]+arms[:j]
def schedule(plan=None):
    for i in range(2):
        for a in rotate(PILOT,i):yield 'pilot',i,a
    if plan:
        for group,size in [(CORE,plan['n']),(EXTRA,plan['m'])]:
            for i in range(size//128):
                for a in rotate(group,i):yield 'formal',i,a
def tier(times,seconds):
    t={a:sum(times[a])/256 for a in PILOT}
    need(all(len(times[a])==2 and math.isfinite(t[a]) and t[a]>0 for a in PILOT),'timing')
    k=sum(t[a] for a in CORE);f=sum(t[a] for a in EXTRA)
    options=[]
    for n,m in [(8192,3072),(8192,0),(6144,0)]:
        cost=math.ceil(1.30*(n*k+m*f))+3600
        options.append([n,m,cost])
        if cost<=seconds:return dict(n=n,m=m,t=t,K=k,F=f,R=seconds,options=options)
    return dict(n=0,m=0,t=t,K=k,F=f,R=seconds,options=options)
def classify(c,screen,s,t):
    if c:return 'P' if 50<=s<=79 or 50<=t<=79 else 'C'
    need(screen in (1,2,3,4,5,6,7,8),'unknown noncombat screen')
    return 'G' if screen in (2,3,4,8) else 'M'
def owner(arm,zone):
    if arm in ('allS','allT'):return arm[-1]=='T'
    if arm in ('G','M'):return arm==zone
    need(arm in PILOT,'unknown arm')
    return arm[0 if zone=='C' else (1 if zone=='P' and len(arm)==3 else -1 if zone in ('G','M') else 0)]=='T'
def semantic(row,a,b):
    if a==b:return False
    if a>=50 or b>=50 or a%5!=b%5:return True
    i=1253+6*(a//5);j=1253+6*(b//5)
    return row[i:i+6].tobytes()!=row[j:j+6].tobytes()
def choose(torch,arm,obs,valid,outputs):
    if len(obs)==0:return []
    single=arm in ('SS','TT')
    need(set(outputs)==({arm[0]} if single else {'S','T'}),'wrong network')
    good=valid.any(1).all()
    for res in outputs.values():
        z=res['logits']
        need(z.shape==valid.shape and z.dtype==torch.float32,'logits shape or precision')
        good=good & (res['legal']==valid).all() & torch.where(valid,z.isfinite(),z.isneginf()).all()
    if single:
        a=outputs[arm[0]]['logits'].argmax(1).tolist()
        need(bool(good),'mask/score')
        return [(x,x,x,arm=='TT') for x in a]
    s,t=(outputs[x]['logits'] for x in 'ST')
    aa,bb=s.argmax(1),t.argmax(1)
    c=obs[:,7]!=0
    p=c&(((aa>=50)&(aa<=79))|((bb>=50)&(bb<=79)))
    g=(~c)&((obs[:,6]==2)|(obs[:,6]==3)|(obs[:,6]==4)|(obs[:,6]==8))
    zones=(c&~p,p,g,~c&~g)
    route=torch.zeros_like(c)
    for zone,flag in zip('CPGM',zones):
        if owner(arm,zone):route|=flag
    chosen=torch.where(route[:,None],t,s).argmax(1)
    good=good & (chosen==torch.where(route,bb,aa)).all()
    z=torch.stack((chosen,aa,bb,route.long()),1).cpu().tolist()
    need(bool(good),'masks/scores/routing')
    return z
def remember(cache,key,val):
    if len(cache)>=12:cache.pop(next(iter(cache)))
    cache[key]=val
def outcome(done,won,steps):
    need(done or steps==4096,'early unfinished')
    return int(done and won),int(not done)
def play(torch,native,policy_mask,nets,arm,ss,guard):
    env=[native.Env() for _ in ss]
    for e,s in zip(env,ss):e.reset(s,10,False,'ironclad')
    active=list(range(len(ss)));cache=[{} for _ in ss]
    counters=[Counter() for _ in ss];zones=[Counter() for _ in ss]
    actions=[bytearray() for _ in ss]
    mixed=arm not in ('SS','TT')
    for step in range(4096):
        if not active:break
        guard()
        frames={i:(env[i].observe(),env[i].mask()) for i in active}
        keys={i:(x.tobytes(),m.tobytes()) for i,(x,m) in frames.items()}
        pending=[i for i in active if keys[i] not in cache[i]]
        if pending:
            xx,mm=map(np.stack,zip(*(frames[i] for i in pending)))
            need(xx.shape==(len(pending),1761) and mm.shape==(len(pending),146),'OBS3')
            x=torch.tensor(xx,device='cuda');m=torch.tensor(mm,device='cuda')
            valid=policy_mask(x,m)
            out={k:nets[k](x,m,actor_only=True) for k in ('ST' if mixed else arm[0])}
            selected=choose(torch,arm,x,valid,out)
            for i,record in zip(pending,selected,strict=True):
                remember(cache[i],keys[i],record);counters[i]['miss']+=1
        for i in active:
            x,m=frames[i];a,s,t,use=cache[i][keys[i]]
            if not x[7] and x[6] not in (1,2,3,4,5,6,7,8):
                save(OUT/('unknown-'+uuid.uuid4().hex+'.json'),dict(seed=ss[i],step=step,screen=float(x[6]),mask=np.flatnonzero(m).tolist()))
                raise ValueError('unknown screen')
            zone=classify(x[7]!=0,x[6],s,t) if mixed or not x[7] else 'combat'
            need((not mixed or bool(use)==owner(arm,zone)) and a==(t if use else s) and m[a],'routing or mask')
            v=counters[i];z=zones[i]
            z[zone]+=1;z[zone+'_assigned']+=int(use)
            v['assigned']+=int(use)
            if mixed and s!=t:
                v['raw']+=1;z[zone+'_raw']+=1;v['changed']+=int(use);z[zone+'_changed']+=int(use)
                if semantic(x,s,t):v['semantic']+=1;z[zone+'_semantic']+=1
            v['discard']+=int(75<=a<=79);v['used']+=int(50<=a<=74)
            if not x[7] and x[6]==7:
                v['rest']+=int(a==81);v['smith']+=int(a==82)
            actions[i].append(a)
            need(env[i].step(int(a)),'illegal action')
        active=[i for i in active if not env[i].done]
    rows=[]
    for i,e in enumerate(env):
        ep=e.episode();v=counters[i];act=bytes(actions[i])
        need(ep['seed']==ss[i] and ep['steps']==len(act) and bytes(ep['actions'])==act and ep['ascension']==10 and not ep['final_act'],'trace mismatch')
        won,cut=outcome(e.done,ep['won'],len(act))
        bosses=Counter();elite=hp=0
        for j,node in enumerate(ep['path']):
            if not node['fought']:continue
            elite+=int(node['room']=='ELITE')
            hp+=node['hp_before']-node['hp_after']
            if node['room']=='BOSS':
                for key in ['act'+str(node['act']),node['encounter']]:
                    bosses[key+'_reached']+=1
                    bosses[key+'_passed']+=int(j<len(ep['path'])-1 or ep['act']>node['act'] or won)
        rows.append(dict(seed=ss[i],arm=arm,weights=W,won=won,cut=cut,act=ep['act'],floor=ep['floor'],
            steps=len(act),hit=len(act)-v['miss'],miss=v['miss'],actions=act.hex(),action_sha=digest(act),
            zones=dict(zones[i]),boss=dict(bosses),elite=elite,hp_loss=hp,potions=ep['potions_used'],
            **{k:v[k] for k in ('raw','semantic','assigned','changed','discard','used','rest','smith')}))
    validate(rows,ss,arm,W)
    return rows

def name(task):
    s,i,a=task
    return f'{s}-{i:03}-{a}'
def block_path(task):return OUT/'blocks'/(name(task)+'.jsonl')
def stamp_path(task):return OUT/'chain'/(name(task)+'.json')
def block(task):
    rows=[json.loads(line) for line in block_path(task).read_bytes().splitlines()]
    for row in rows:
        seq=bytes.fromhex(row['actions'])
        need(len(seq)==row['steps'] and digest(seq)==row['action_sha'],'action integrity')
    validate(rows,seeds(*task[:2]),task[2],W)
    return rows
def match(ref,rows):
    fields=('seed','actions','won','floor','cut','hit','miss')
    need(all(all(a[k]==b[k] for k in fields) for a,b in zip(ref,rows,strict=True)),'wrapper mismatch')
def commit(task,rows,prev,began,progress):
    p=block_path(task)
    write(p,b''.join(encode(x)+b'\n' for x in rows))
    h=sha(p)
    stamp=stamp_path(task)
    save(stamp,dict(task=task,hash=h,prev=prev,wall=time.time(),seconds=time.monotonic()-began,
                    changed=sum(x['changed'] for x in rows)))
    progress['head']=sha(stamp)
    progress['count']+=1
    log('timings.jsonl',task=task,seconds=time.monotonic()-began)
def replay(b):
    plan=read(PLAN) if PLAN.exists() else None
    need((plan is not None)==('plan_hash' in b),'missing or unsealed plan')
    if plan:need(b.get('plan_hash')==sha(PLAN),'plan seal')
    hist={};prev=b['seal'];gap=False
    for task in schedule(plan):
        p=block_path(task);mark=stamp_path(task)
        if not mark.exists():
            gap=True
            if p.exists():
                # Retain a data file whose commit marker never reached disk.
                need(not p.is_symlink(),'unsafe orphan')
                prior=p.with_suffix('.orphan.'+uuid.uuid4().hex)
                os.link(p,prior);p.unlink()
                log('retry.jsonl',task=task,orphan=prior.name)
            continue
        rec=read(mark)
        need(not gap and rec['task']==list(task) and rec['prev']==prev and rec['hash']==sha(p),'noncontiguous or changed block')
        prev=sha(mark);hist[task]=rec
    need(len(hist)==len(list((OUT/'chain').glob('*.json')))==len(list((OUT/'blocks').glob('*.jsonl'))),'unexpected block')
    return hist,dict(head=prev,count=len(hist))
def health(v,initial=False):
    for k in ('edge_c','hotspot_c','free_mib','used_mib','commit_free_mib','ram_free_mib'):
        need(isinstance(v.get(k),(int,float)) and math.isfinite(v[k]),'missing '+k)
    need(0<v['edge_c']<84 and 0<v['hotspot_c']<100 and v['free_mib']>=850 and v['used_mib']>=0,'GPU protection')
    return not initial or (v['free_mib']>=9842 and v['edge_c']<78 and v['hotspot_c']<95 and
        v['commit_free_mib']>=13312 and v['ram_free_mib']>=4608)
def offset_seed(stage,i,base):
    return base+2048*i+int.from_bytes(hashlib.sha256(f'A1|{stage}|{i}'.encode('ascii')).digest()[:4],'big')%512
def low(since,now,free):
    if free>=1024:return None,False
    start=now if since is None else since
    return start,now-start>=30
def free():return shutil.disk_usage(R).free
def adl():
    from spire1.amd_windows import ADL
    return ADL()
def telemetry(gpu):
    from spire1.amd_windows import ram
    return dict(**gpu.read(),**ram())
def running(b):
    if (R/'DRAIN').exists():return 'manual'
    if free()<2*2**30:return 'disk'
    if remain(b)<=0:return 'timeout'
    return None
class Stop(Exception):pass
def observe(torch,b,gpu,done,event):
    since=None
    try:
        while not done.is_set():
            v=telemetry(gpu)
            log('amd.jsonl',**v,allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
                peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved())
            health(v)
            since,pressure=low(since,time.monotonic(),v['commit_free_mib'])
            why=running(b) or ('memory' if pressure else None)
            if why:event.append(why);return
            done.wait(.5)
    except BaseException:
        traceback.print_exc();os._exit(75)
def fingerprints(nets):
    return {k:[(name,x.data_ptr(),x._version) for name,x in net.state_dict(keep_vars=True).items()] for k,net in nets.items()}
def check_ema(nets):
    import torch
    for k,net in nets.items():
        ref=torch.load(WEIGHTS[k],map_location='cpu',weights_only=True)['ema']
        need(not net.training and all(torch.equal(v.cpu(),ref[n]) for n,v in net.state_dict().items()),'EMA mutated')
        del ref
def load_nets(torch):
    from spire1.env import ENGINE as engine,native
    from spire1.train import restore
    need(engine==ENGINE and Path(native.__file__).resolve()==PYD and (native.OBS_VERSION,native.OBS_SIZE,native.N_ACTIONS)==(3,1761,146),'engine')
    nets={}
    for k,size,step in [('S','19m-ref',1082298368),('T','4m-ref',3800085888)]:
        net,ck=restore(WEIGHTS[k],'cuda')
        need(ck['engine']==ENGINE and ck['args']['size']==size and ck['samples']==step and not net.training,'weights')
        need(all(p.dtype==torch.float32 and p.is_cuda and p.device.index==0 for p in net.parameters()),'precision or device')
        nets[k]=net.eval().requires_grad_(False)
        del ck
    imported={}
    for n,m in list(sys.modules.items()):
        if n=='sts_env' or n.startswith('spire1.'):
            p=Path(m.__file__).resolve()
            need(p.is_relative_to(SRC),'wrong import')
            imported[n]=[str(p),sha(p)]
    log('runtime.jsonl',modules=imported,torch=torch.__version__,hip=torch.version.hip,
        gpu=str(torch.cuda.get_device_properties(0)),native_bf16=True,engine=engine)
    return nets
def check_ready(task,rows):
    phase,i,a=task
    if phase!='pilot':return
    lookup={'allS':'SS','allT':'TT','SS':'allS','TT':'allT'}
    if a in lookup:
        peer=('pilot',i,lookup[a])
        if stamp_path(peer).exists():
            match(block(peer),rows)

def pilot_lock(b,hist):
    need(len(hist)==24 and all(any(hist['pilot',i,a]['changed']>0 for i in range(2)) for a in ('TS','ST')),'ineffective substitution')
    for a,ref in [('allS','SS'),('allT','TT')]:
        for i in range(2):match(block(('pilot',i,ref)),block(('pilot',i,a)))
    times={a:[hist['pilot',i,a]['seconds'] for i in range(2)] for a in PILOT}
    plan=tier(times,remain(b))
    save(PLAN,plan);b['plan_hash']=sha(PLAN);save(BUD,b,True)
    return plan
def last_telemetry():
    with (LOG/'amd.jsonl').open('rb') as f:
        f.seek(max(0,f.seek(0,2)-4096))
        return json.loads(f.read().splitlines()[-1])
def worker(b,token):
    sealed(b)
    need(b['status']=='running' and token==b['token'] and os.environ.get('A1_WORKER')==token,'controller token')
    hist,progress=replay(b)
    need(progress==b['progress'],'resume boundary')
    with closing(adl()) as pre:
        initial=telemetry(pre)
        log('startup.jsonl',**initial)
        need(health(initial,True) and free()>=9*2**30,'startup headroom')
    import torch
    from spire1.amd_windows import verify
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest')
    verify(1)
    props=torch.cuda.get_device_properties(0)
    torch.cuda.set_per_process_memory_fraction(8192*2**20/props.total_memory,0)
    done=threading.Event();event=[]
    def guard():
        if event:raise Stop(event[0])
        if remain(b)<=0:raise Stop('timeout')
    reason='complete';task=None
    with closing(adl()) as gpu:
        v=telemetry(gpu);log('launch.jsonl',**v)
        need(health(v) and v['free_mib']>=9842 and v['edge_c']<78 and v['hotspot_c']<95 and free()>=9*2**30,'GPU startup headroom')
        thread=threading.Thread(target=observe,args=(torch,b,gpu,done,event),daemon=True)
        thread.start()
        try:
            nets=load_nets(torch)
            from spire1.env import native
            from spire1.model import policy_mask
            original=fingerprints(nets)
            plan=read(PLAN) if PLAN.exists() else None
            with torch.inference_mode():
                while True:
                    for task in schedule(plan):
                        if task in hist:continue
                        phase,i,a=task;guard()
                        estimate=max([h['seconds'] for key,h in hist.items() if key[2]==a][-2:]+[128*plan['t'][a] if plan else 0])
                        if remain(b)<=max(1,math.ceil(estimate*1.3)):raise Stop('insufficient_time')
                        began=time.monotonic()
                        log('attempts.jsonl',task=task,token=token)
                        rows=play(torch,native,policy_mask,nets,a,seeds(phase,i),guard)
                        torch.cuda.synchronize()
                        need(original==fingerprints(nets),'changed parameters')
                        check_ready(task,rows)
                        guard()
                        commit(task,rows,progress['head'],began,progress)
                        hist[task]=read(stamp_path(task))
                        print(name(task),progress['count'],round(time.monotonic()-began,2),flush=True)
                        del rows
                    if plan:break
                    guard()
                    plan=pilot_lock(b,hist)
                    if not plan['n']:raise Stop('insufficient_time')
            check_ema(nets)
            guard()
        except Stop as exc:
            reason=str(exc)
            if 'original' in locals():need(original==fingerprints(nets),'changed parameters')
        finally:
            done.set();thread.join()
    reason=running(b) or (event[0] if event else reason)
    if reason=='memory':
        v=last_telemetry()
        need(health(v) and v['commit_free_mib']<1024,'memory telemetry inconsistent')
    save(OUT/('exit-'+token+'.json'),dict(reason=reason,progress=progress,task=task,token=token,
         memory_flag=event==['memory'],seal=b['seal'],end=clock()))

def lockset(stack):
    import msvcrt
    paths=[R/'locks'/n for n in ['controller.lock','training.lock','amd19-gpu0.lock']]
    for root in R.parent.glob('SpireNet-*'):
        if root==R:continue
        paths.extend((root/'checkpoints').glob('amd19-gpu0.lock'))
        paths.extend((root/'checkpoints').glob('*/training.lock'))
        paths.extend((root/'results').glob('*/controller.lock'))
    need(R.parent/'SpireNet-STS1-19M-633M/checkpoints/amd19-gpu0.lock' in paths,'legacy GPU lock missing')
    for p in sorted(paths):
        f=stack.enter_context(p.open('a+b' if p.parent==R/'locks' else 'r+b'))
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
    return sorted(paths)
def idle():
    cmd=r"""$ErrorActionPreference='Stop'
    $own=@($PID,SELF,LAUNCHER)
    $workers=Get-CimInstance Win32_Process | Where-Object { $_.Name -match '^python(w)?(3(.12)?)?\.exe$' -and $_.ProcessId -notin $own }
    $engines=Get-CimInstance Win32_PerfFormattedData_GPUPerformanceCounters_GPUEngine |
      Where-Object { $_.Name -match 'engtype_(Compute|CUDA)' -and $_.UtilizationPercentage -gt 0 }
    if($workers -or $engines){throw 'another compute job or Python worker'}
    (Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory
    """.replace('SELF',str(os.getpid())).replace('LAUNCHER',str(os.getppid()))
    mem=int(subprocess.check_output(['pwsh','-NoProfile','-Command',cmd],timeout=25).strip())
    need(14*2**30<mem<=17*2**30,'system RAM mismatch')
    return mem
def stability(b,seconds):
    started=None
    with closing(adl()) as gpu:
        while not running(b):
            v=telemetry(gpu);log('recovery.jsonl',**v)
            if free()>=9*2**30 and health(v,True):
                if started is None:started=time.monotonic()
                if time.monotonic()-started>=seconds:return True
            else:started=None
            time.sleep(.5)
    return False
def memory_ok(b,end,current):
    return (end['reason']=='memory' and end['memory_flag'] and b['token']==end['token']
            and b['seal']==end['seal'] and end['progress']==current and len(b['recoveries'])<4)

def summary(b):
    hist,progress=replay(b)
    plan=read(PLAN) if PLAN.exists() else None
    missing=[name(t) for t in schedule(plan) if t not in hist]
    extra=dict(phase_seconds={},missing=missing,commit=progress,plan=plan)
    for t,h in hist.items():
        stage=t[0]+'-'+t[2]
        extra['phase_seconds'][stage]=extra['phase_seconds'].get(stage,0)+h['seconds']
    retries=Counter()
    if (LOG/'attempts.jsonl').exists():
        for line in (LOG/'attempts.jsonl').read_bytes().splitlines():retries[name(json.loads(line)['task'])]+=1
    extra['repeats']={k:v-1 for k,v in retries.items() if v>1}
    resources={}
    if (LOG/'amd.jsonl').exists():
        with (LOG/'amd.jsonl').open() as f:
            for line in f:
                v=json.loads(line)
                for key in ['peak_allocated','peak_reserved','used_mib','hotspot_c','edge_c','commit_free_mib','ram_free_mib','free_mib']:
                    fun=min if 'free' in key else max
                    resources[key]=fun(resources.get(key,v[key]),v[key])
    extra['resources']=resources
    panels={};primary=None;sub=None
    if plan and plan['n'] and b['status'] not in ('error','interrupted'):
        for a in CORE+EXTRA:
            n=plan['n'] if a in CORE else plan['m']
            if not n:continue
            data=[]
            for i in range(n//128):
                task=('formal',i,a)
                if task not in hist:break
                for r in block(task):
                    r.pop('actions');data.append(r)
            if len(data)==n:
                validate(data,[sparse('formal',j) for j in range(n)],a,W)
                panels[a]=data
        if all(a in panels for a in CORE):
            cols=('won','floor','cut','act','steps','action_sha')
            header=['seed']+[a+'_'+c for a in CORE+EXTRA if a in panels for c in cols]
            lines=[','.join(header)]
            for i,x in enumerate(panels['SS']):
                lines.append(','.join([str(x['seed'])]+[str(panels[a][i][c]) if i<len(panels[a]) else '' for a in CORE+EXTRA if a in panels for c in cols]))
            write(OUT/'paired.csv',('\n'.join(lines)+'\n').encode())
            primary=analyze({a:panels[a] for a in CORE})
            if plan['m'] and all(a in panels for a in EXTRA):
                sub=analyze({a:z[:plan['m']] for a,z in panels.items()},True)
    extra.update(core=primary,exploratory=sub,arms={a:describe(z) for a,z in panels.items()})
    label=primary['label'] if primary else '协议未完成'
    lines=[label+'。'+(primary['reason'] if primary else '未获得锁定的完整核心结果。'),
        '',f"状态 {b['status']}，已提交 {len(hist)} 批，内存恢复 {len(b['recoveries'])} 次。附加分析"+('完成。' if sub else '未执行或未完成。'),
        '固定 EMA 推理，训练 0 步。混合路由不能当作独立学生成绩，贡献为两种替换顺序的平均，不是可恢复上限。分幕条件通过率受前序策略影响。','',
        '## 正式面板','|策略|局数|胜率%|平均楼层|截断|原始分歧率|语义分歧率|教师指定率|实际改选率|','|---|---|---|---|---|---|---|---|---|']
    def fmt(x):return '—' if x is None else f'{x:.6g}'
    for a,d in extra['arms'].items():
        lines.append('|'+ '|'.join([a,str(d['n']),fmt(d['win_pct']),fmt(d['mean_floor']),str(d['totals']['cut']),*map(fmt,d['rates'].values())])+'|')
    for title,stats in [('核心',primary),('附加探索，仅完整前缀',sub)]:
        if not stats:continue
        lines.extend(['','## '+title,f"母种子 {stats['n']}，前提 {stats['prerequisite']}，主定位 {stats['primary']}，搭档差异 {stats['heterogeneity']}。",
            '|比较|百分点|95%区间|循环块32|精确或正态p|Holm p|左独赢/右独赢/同胜/同负|楼层差|截断差局数|',
            '|---|---|---|---|---|---|---|---|---|'])
        for name_,q in {**stats['pairs'],**stats['effects']}.items():
            bounds=lambda k:'['+', '.join(map(fmt,q[k]))+']'
            lines.append('|'+ '|'.join([name_,fmt(q['pp']),bounds('ci'),bounds('circular32'),fmt(q['p']),fmt(q.get('holm')),
                '/'.join(str(q.get(k,'—')) for k in ['left','right','both','neither']),fmt(q['floor']),fmt(q.get('cuts'))])+'|')
    lines+=['','G₀ 为 TT−SS，D 为 TS−ST。前两关未通过时简单效应只作探索。交互使用配对标准误双侧正态检验。单网无师生分歧测量。P 指任一网络建议药水操作时的接管。','',
            '## 资源与各阶段耗时（显存分配器为字节，整卡和系统余量为 MiB，耗时为秒）',json.dumps(resources),json.dumps(extra['phase_seconds'])]
    for a,d in extra['arms'].items():
        lines+=['','### '+a+' 分幕进入、未通关及操作计数',json.dumps(d['totals']),'','首领到达与通过计数',json.dumps(d['boss'],ensure_ascii=False)]
    extra['technical_consistency']=bool(plan)
    extra['elapsed']=elapsed(b['start'])
    extra['artifacts']=[str(p.relative_to(OUT)) for p in OUT.rglob('*') if '.partial.' in p.name or '.orphan.' in p.name]
    lines+=['','技术面板包装器逐动作一致性与有效替换校验'+('已通过。' if plan else '未全部完成。'),
            f"运行 ID {b['run_id']}。开始时间 {time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(b['start']['wall']))}。登记摘要 {b['seal']}。",
            '分区中 C 是双方均不提药水的战斗状态，P 是至少一方建议使用或丢弃药水的战斗状态，G/M 是两类战斗外状态。单网战斗只统计合计。']
    if sub:
        lines+=['','附加分析仅作探索，C/P/N 为其他两项均衡平均后的替换差，CP、CN、PN、CPN 为差分交互。ST−M 与 ST−G 对应已替换另一分区时的 G 与 M。']
    for a,d in extra['arms'].items():
        lines+=['',a+' 首领条件通过率（仅作描述）']
        for k,v in d['boss'].items():
            if k.endswith('_reached') and v:
                key=k[:-8]; num=d['boss'].get(key+'_passed',0)
                lines.append(f'- {key} {num}/{v}（{num/v:.2%}）')
    if b.get('error'):lines.append('异常 '+b['error'])
    lines+=['',f"累计墙钟 {extra['elapsed']:.1f} 秒，未提交 {len(missing)} 批。楼层区间及详细分区统计见 report.json。"]
    save(OUT/'report.json',extra);write(OUT/'SUMMARY.md',('\n'.join(lines)+'\n').encode())

def run(manual=False):
    if manual:
        b=read(BUD)
        sealed(b)
        need(b['status'] in ('manual','memory','disk','error','running') and remain(b)>0,'not resumable')
        need(not (R/'DRAIN').exists(),'manual pause remains')
    else:
        need(not BUD.exists() and REG.exists() and not any(OUT.iterdir()),'existing or unregistered run')
        b=dict(start=clock(),status='initializing',seal=sha(REG),run_id=read(REG)['run_id'],recoveries=[])
        save(BUD,b)
    try:
        sealed(b)
        with ExitStack() as stack:
            paths=lockset(stack)
            log('preflight.jsonl',locks=list(map(str,paths)),ram=idle(),disk=free(),python=sys.version,exe=sys.executable)
            need(free()>=9*2**30 and not running(b),'preflight failed')
            if manual:
                history=OUT/'interruptions'/uuid.uuid4().hex
                save(history/'budget.json',b)
                for p in (OUT/'report.json',OUT/'SUMMARY.md',OUT/'paired.csv'):
                    if p.exists():p.rename(history/p.name)
                _,b['progress']=replay(b)
                b['revision']=sha(R/'registration-A12.json')
                b.setdefault('manual_resumes',[]).append(clock())
            else:b['progress']=dict(head=b['seal'],count=0)
            while True:
                sealed(b)
                need(not running(b),'stopped')
                token=uuid.uuid4().hex
                b.update(token=token,status='running')
                save(BUD,b,True)
                child=subprocess.run([sys.executable,'-B','-X','utf8','-u',str(R/'swap_eval_A12.py'),'_worker',token],cwd=R,
                    env=dict(os.environ,A1_WORKER=token))
                b=read(BUD)
                need(child.returncode==0,'nonzero worker '+str(child.returncode))
                end=read(OUT/('exit-'+token+'.json'))
                sealed(b);hist,current=replay(b)
                need(end['progress']==current and end['token']==token and end['seal']==b['seal'],'invalid exit')
                b.update(status=end['reason'],progress=current,last=end)
                save(BUD,b,True)
                if not memory_ok(b,end,current) or running(b):break
                wait=60*2**len(b['recoveries'])
                if not stability(b,wait):
                    b['status']=running(b) or 'memory';break
                need(paths==lock_paths_now(paths) and read(OUT/('exit-'+token+'.json'))==end,'lock or flag changed')
                idle();sealed(b)
                need(replay(b)[1]==current,'boundary changed')
                b['recoveries'].append(dict(token=token,time=clock(),wait=wait,progress=current))
    except BaseException as exc:
        b.update(status='error',error=repr(exc));traceback.print_exc()
    finally:
        save(BUD,b,True)
        try:summary(b)
        except BaseException as exc:
            b.update(status='error',report_error=repr(exc));traceback.print_exc()
        b.update(finished=clock(),seconds=elapsed(b['start']))
        b['overrun']=b['seconds']>43200
        save(BUD,b,True)
    print(b['status'],b['seconds'])
    if b['status']=='error':sys.exit(1)
def lock_paths_now(paths):return [p for p in paths if p.is_file()]
if __name__=='__main__':
    os.environ.update(SPIRE_PUBLIC_GPUS='0',OMP_WAIT_POLICY='PASSIVE',TORCH_BLAS_PREFER_HIPBLASLT='1')
    need(sys.dont_write_bytecode and sys.flags.optimize==0,'use -B, no optimization')
    if sys.argv[1:] in (['run'],['resume','--authorized']):
        import msvcrt
        with (R/'locks/entry.lock').open('a+b') as entry:
            entry.seek(0);msvcrt.locking(entry.fileno(),msvcrt.LK_NBLCK,1)
            need(sys.argv[1]=='resume','A1.2 only resumes the original run')
            run(True)
    elif len(sys.argv)==3 and sys.argv[1]=='_worker':
        import msvcrt
        with (R/'locks/worker.lock').open('a+b') as worker_lock:
            worker_lock.seek(0);msvcrt.locking(worker_lock.fileno(),msvcrt.LK_NBLCK,1)
            worker(read(BUD),sys.argv[2])
    else:raise SystemExit('run only')

