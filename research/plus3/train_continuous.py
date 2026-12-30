import training_limits
from guard_shared import Guard,atomic,ROOT,UUIDS
from continuous_plan import BASE,E0,SRC,SOURCE,BRIDGE,BRIDGE_SHA,check
from argparse import ArgumentParser,Namespace
from pathlib import Path
import time,os,copy,hashlib,json,itertools,subprocess,sys
ap=ArgumentParser()
ap.add_argument('--mode',choices=['smoke','train'],required=True)
ap.add_argument('--run',required=True)

ap.add_argument('--hours',type=float,default=8)
ap.add_argument('--resume',action='store_true')
ap.add_argument('--from-plus',action='store_true',help='initialize a new output folder from the migrated Plus3 checkpoint')
ap.add_argument('--preflight',action='store_true',help='read only; CPU checkpoint and budget validation, exit before creating any GPU context or run folder')
ap.add_argument('--dedicated-learners',type=int,default=3,choices=[3])
ap.add_argument('--schedule',choices=['legacy','reverse','pinned','side','interleave','interleave_side','threads','threads_side'],default='interleave')

ap.add_argument('--actor-share',type=float,default=0.40)
ap.add_argument('--five-share',type=float,required=True)
o=ap.parse_args()
assert o.actor_share==0.40 and 0<=o.five_share<=1.20 and o.schedule=='interleave'
if o.from_plus==o.resume:raise ValueError('choose exactly one source')
assert o.mode=='train' and o.five_share==0.28 and o.run=='continuous' and o.hours==12
CONTROL=ROOT/'continuous_ctl'
PAUSE=CONTROL/'PAUSE'
if o.from_plus and (ROOT/o.run/'latest.pt').exists():raise FileExistsError(ROOT/o.run)
o.resume=True
check()
guard=None if o.preflight else Guard(o.run,int(o.hours*3600))
run=ROOT/o.run
ckpt=run/'latest.pt'
if ckpt.exists()!=(o.resume and not o.from_plus) or (not o.resume and (run/'train.jsonl').exists()): raise ValueError('resume mismatch')
import torch,numpy as np
from spire1.train import Actor,Course,Spire1,ENGINE,restore,finish_publication
from spire1 import amd_fusion,amd_frozen
from spire1.precision import enable_bf16_residual
from spire1.rollout import RolloutGraphs
from share_r12 import Multi
from split_actor import SplitActor
if not o.preflight:guard.configure(torch)
def digest(file):
    h=hashlib.sha256()
    with open(file,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
base=ROOT/'weights/resume-ctrl-1082298368.pt'
tp=ROOT/'weights/teacher-3800085888.pt'
if digest(base)!='cb9311470774704ddf0a0c4f03da9c3ef0a29a86ee825ad847fe2e66d5f8e286': raise RuntimeError('checkpoint identity')
if digest(tp)!='72f22c6c94043cb6c13eb9f35e640f49895cc6d462b850fe7c8c64cb233dcf9e': raise RuntimeError('teacher identity')
source=SRC if o.from_plus else ckpt
if o.from_plus and digest(source)!=SOURCE:
    raise RuntimeError('Plus3 checkpoint SHA mismatch')
ck=torch.load(source,map_location='cpu',weights_only=True)
start,total,count=ck['step'],ck['samples'],ck['episodes']
assert total==start*77824
if o.resume:
    assert ck['args']['run']==o.run and ck['job_mode']=='train'
    if o.from_plus:assert start==BASE and total==BASE*77824 and ck['optimizer']['param_groups'][0]['ema_steps']==E0
    else:assert ck['args']['five_share']==o.five_share and start>=BASE
    assert start>=BASE
course=Course(ck['course'])
args=Namespace(**ck['args'])
assert (args.size,args.teacher_sha256,ck['engine'],ck['kick_release'])==('19m-plus3',digest(tp),ENGINE,None)
assert (args.horizon,args.envs,args.batch,args.epochs,args.micro)==(256,304,8192,1,384)
assert (args.kick_pi,args.kick_v,args.publish_after,args.acting_weights)==(1.5,0.5,2,'online')
assert args.loop_depth==3 and args.plus_start==BASE and args.plus_start_ema==E0 and args.plus_plan=='shared-lr'
assert args.kl_feedback and args.s49 and args.critic_audit and args.fine_buckets and args.bf16 and args.bf16_cache and args.bf16_residual
assert course.weights()=={10:1.0} and args.confidence_mode=='fixed' and not args.episode_aux
args.run=o.run
args.dispatch=o.schedule
args.actor_share=o.actor_share
args.five_share=o.five_share
args.device='cuda:0'
args.teacher=str(tp)
args.resume=str(source)
args.actor_gpu=3
args.s49_solo=args.amd_solo=args.packed_save=False
args.solo_host=True
args.updates=None
args.save_every=10
args.learners=4
args.shared_before_p2=True
args.training_seed_offset=1500000000 if o.mode=='train' else 1520000000
if o.preflight:
    net=Spire1(args.size,args.text)
    net.load_state_dict(ck['model'],strict=True)
    net.load_state_dict(ck['ema'],strict=True)
    assert all(torch.isfinite(t).all() for t in net.state_dict().values())
    assert len(ck['optimizer']['state'])==(189 if o.from_plus else 224)
    assert net.turn.depth==3 and not net.turn.bypass
    print('CPU-only preflight OK',args.run,source.name,'initial step',start,'initial samples',total,'schedule',o.schedule,'actor_share',o.actor_share,
          'ema_steps',ck['optimizer']['param_groups'][0]['ema_steps'])
    raise SystemExit(0)
torch.manual_seed(args.seed)
net=Spire1(args.size,args.text)
net.load_state_dict(ck['model'])
ema=copy.deepcopy(net).requires_grad_(False).eval()
ema.load_state_dict(ck['ema'])
if o.from_plus:
    assert digest(BRIDGE)==BRIDGE_SHA
    official=torch.load(BRIDGE,map_location='cpu',weights_only=True)['ema']
    assert all(torch.equal(v,ema.state_dict()[k]) for k,v in official.items())
    assert all(torch.equal(v,net.turn.state_dict()[k]) for k,v in ema.turn.state_dict().items())
    del official
teacher,meta=restore(tp)
assert meta['args']['size']=='4m-ref' and meta['args']['s36'] and meta['args']['hero']==args.hero
teacher.requires_grad_(False)
del meta
if args.bf16_residual: enable_bf16_residual(net)
if args.amd_fusion:
    amd_fusion.enable(net)
    amd_fusion.enable(teacher)
nets=[copy.deepcopy(net).to(i) for i in range(4)]
actors=[copy.deepcopy(net).requires_grad_(False).eval().to(i) for i in reversed(range(2,4))]
net=nets[0]
ema=ema.to(0)
teacher=teacher.to(0)
amd_frozen.prepare(teacher,actors[0],teacher_cache=True,bf16_cache=True)
for other in actors[1:]: amd_frozen._install_linear_cache(other)
teachers=[teacher]+[copy.deepcopy(teacher).to(i) for i in range(1,4)]
opt=torch.optim.AdamW(net.parameters(),lr=args.lr,eps=1e-5,weight_decay=.0001,fused=True)
opt.load_state_dict(ck['optimizer'])
pg=opt.param_groups[0]
assert pg['fused'] and len(opt.state)==(189 if o.from_plus else 224)
assert len(list(net.parameters()))==224 and net.turn.depth==3 and not net.turn.bypass
assert all(x.turn.depth==3 and not x.turn.bypass for x in [*nets,*actors,ema])
assert len(opt.param_groups)==1 and 'turn_role' not in pg
print('PLUS3 active, 3 shared passes, TargetPair + ChoiceMemory, same LR, extra battle outcome coefficient 0.12')
assert pg['ema_steps']>=E0
print('RESUME',start,total,count,'ema',pg['ema_steps'],'cap',pg['rollout_lr_cap'],'params',sum(p.numel() for p in net.parameters()))
torch.set_rng_state(ck['rng'])
torch.cuda.set_rng_state(ck['cuda_rng'],0)
audit_history=ck.get('audit_history',[])
del ck
guard.tick()
actor=Actor(args,start+args.training_seed_offset,course)
actor.rng.manual_seed(args.seed+start*31337)
sample=(torch.from_numpy(actor.env.obs.copy()),torch.from_numpy(actor.env.mask.copy()).bool())
from spire1.fast import lengths
from _solo_lengths import lengths as native_lengths
assert all(np.array_equal(x,y) for x,y in zip(lengths(*sample),native_lengths(sample[0].numpy(),sample[1].numpy())))
actor.acquire_obs=lambda:torch.empty((args.horizon,args.envs,1761),pin_memory=True)
fast=Multi(nets,teachers,args,sample,ema,actors,verify=(o.mode=='smoke' or not o.resume or o.from_plus))
guard.tick()
fast.schedule=o.schedule
print('schedule',fast.schedule,'mode',o.mode)
with torch.cuda.device(3):
    actor.fast=SplitActor(actors,sample,check=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
print('graphs ready in',round(time.monotonic()-guard.start,2),'s',flush=True)
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from guard_shared import PHYSICAL
from statistics import mean
window=deque(audit_history,maxlen=50)
clock=time.monotonic
hist=deque(maxlen=30)
nrows=args.envs*args.horizon
last=None
active=course.clock
ts=clock()
import threading
def collect_monitor():
    import pynvml as nv
    with open(run/'util.jsonl','a') as out:
        while not mstop.is_set():
            when=time.time()
            v=[]
            for h in guard.gpus:
                x=nv.nvmlDeviceGetUtilizationRates(h)
                v.append([x.gpu,x.memory,round(nv.nvmlDeviceGetPowerUsage(h)*.001,2),nv.nvmlDeviceGetTemperature(h,0)])
            print(json.dumps([when,v]),file=out,flush=True)
            mstop.wait(.2)
mstop=threading.Event()
monitor=threading.Thread(target=collect_monitor,daemon=True)
monitor.start()
def host(obj):
    if isinstance(obj,torch.Tensor): return obj.detach().to('cpu',non_blocking=True,copy=True)
    if isinstance(obj,dict): return {k:host(v) for k,v in obj.items()}
    if isinstance(obj,(tuple,list)): return type(obj)(host(v) for v in obj)
    return obj

def commit(state,archive,terminal):
    tmp=run/'latest.tmp'
    with open(tmp,'wb') as f:
        torch.save(state,f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(ckpt)
    if archive or terminal:
        saved=run/('resume-%s.pt'%state['samples'])
        if not saved.exists(): os.link(ckpt,saved)
        elif not terminal: raise RuntimeError('archive already exists')
    if archive or terminal:
        policy={k:state[k] for k in ['args','engine','ema','step','samples','episodes','course']}
        t=run/'policy.tmp'
        torch.save(policy,t)
        t.replace(run/('policy-%s.pt'%state['samples']))
    atomic(run/'checkpoint.json',dict(step=state['step'],samples=state['samples'],bytes=ckpt.stat().st_size,
            ema_steps=state['optimizer']['param_groups'][0]['ema_steps'],unix=time.time(),terminal=terminal))

def save(step,terminal=False):
    global writing
    if writing: writing.result()
    state=host(dict(args=vars(args),engine=ENGINE,model=net.state_dict(),ema=ema.state_dict(),
        optimizer=opt.state_dict(),step=step,samples=total,episodes=count,rng=torch.get_rng_state(),
        cuda_rng=torch.cuda.get_rng_state(0),recent=[],kick_release=None,course=course.state(),
        audit_history=list(window),job_mode=o.mode))
    torch.cuda.current_stream(0).synchronize()
    writing=writer.submit(commit,state,(step-BASE)%386==0,terminal)

def collect(version,mark):
    t=clock()
    with torch.cuda.device(3):
        data,episodes,_=actor.collect(actors[0],version)
    return data,episodes,mark,clock()-t

def submit(version):
    global future
    if guard.stop.is_set(): return
    mark=pg['ema_steps']
    fast.snapshot()
    future=pool.submit(collect,version,mark)

def audit(trained,stop):
    window.append((trained,int(stop)))
    if len(window)==50:
        a=list(window)
        halves=(a[:25],a[25:])
        if (all(sum(n for n,_ in x)<.95*25*nrows for x in halves)
            or all(sum(k for _,k in x)>=3 for x in halves)):
            (run/'DRAIN').touch()
            guard.request('KL/row utilization audit')

def epoch(step,begin,data,eps,mark,actor_s,wait_s):
    global total,count,future
    before=pg['ema_steps']
    assert 0<=before-mark<=8 and data['obs'].shape==(nrows,1761)
    future=None
    fast.trace=False
    fast.accept(data)
    if not guard.stop.is_set() and not PAUSE.exists():
        fast.publish_pending=lambda:submit(step-1)
    t=clock()
    metrics=fast.learn(ema,opt,data)
    finish_publication(fast)
    learn=clock()-t
    assert pg['ema_steps']-before==metrics['minibatches']
    assert len(opt.state)==224
    if step<=start+5 or (step-BASE)%20==0 or (step-BASE)%386==0:
        from spire1.expand import gradient_metrics
        g=gradient_metrics(net.turn)
        g['loop_qkv']=float(net.turn.qkv.weight.grad.norm())
        g['combat_policy']=float(net.turn.final[-1].weight.grad[0].norm())
        g['combat_outcome']=float(net.turn.final[-1].weight.grad[1:].norm())
        g['policy_head_l2']=float(net.turn.final[-1].weight[0].detach().norm())
        g['policy_ema_l2']=float(ema.turn.final[-1].weight[0].norm())
        import math
        if not all(math.isfinite(v) for v in g.values()):raise FloatingPointError('nonfinite Plus3 gradients')
        metrics['plus3']=g
        if step<=start+3:print('PLUS3 diagnostics',step,g,flush=True)
    assert metrics['trained_rows']==min(nrows,metrics['minibatches']*args.batch)
    assert (metrics['trained_rows']==nrows or metrics['kl_stop']) and metrics['max_kl']>=-1e-5
    assert all(e['ascension']==10 for e in eps)
    audit(metrics['trained_rows'],metrics['kl_stop'])
    count+=len(eps)
    total+=nrows
    assert not course.ingest(eps,active+clock()-ts,step)
    course.snapshot_due()
    elapsed=clock()-ts
    row=dict(**metrics,step=step,samples=total,episodes=count,completed=len(eps),unix=time.time(),
        won=sum(int(e['won'] and not e['truncated']) for e in eps),cuts=sum(int(e['truncated']) for e in eps),
        run=o.run,actor_s=actor_s,wait_s=wait_s,learn_s=learn,round_s=clock()-begin,
        actor_detail={k:v for k,v in data['_timing'].items() if k!='entity_hist'},published_step=mark,
        pre_step=before,lag_steps=before-mark,ema_steps=pg['ema_steps'],active_s=round(elapsed,3),
        launch_s=round(clock()-guard.start,3),sps=round((step-start)*nrows/elapsed,1),
        physical=PHYSICAL,actor_gpu_physical=[5,4],actor_rows=nrows,learners_physical=PHYSICAL,
        reserved_peak_mib=[torch.cuda.max_memory_reserved(i)//2**20 for i in range(4)],
        allocated_peak_mib=[torch.cuda.max_memory_allocated(i)//2**20 for i in range(4)])
    if step==start+1: row['verification']=fast.proof
    if hist: row['recent_sps']=round((total-hist[0][1])/(elapsed-hist[0][0]),1)
    hist.append((elapsed,total))
    return row

atomic(run/f'manifest-{start}.json',dict(argv=vars(o),params=vars(args),physical=PHYSICAL,uuids=UUIDS,
      source_sha=digest(source),torch=torch.__version__,start=start,initial_samples=total,stop_step=last,
      time=time.time(),code={p.name:digest(p) for p in (ROOT/'train_continuous.py',ROOT/'share_r12.py',ROOT/'split_actor.py',ROOT/'guard_shared.py',ROOT/'run.sh')},
      initial_ema_steps=pg['ema_steps'],initial_lr_ceiling=pg['rollout_lr_cap']))
writing=None
future=None
done=start
child=None
lastwatch=0
def monitor_tick():
    global child,lastwatch
    if child is not None and child.poll() is None:return
    now=clock()
    if now-lastwatch<30 or not (CONTROL/'monitor.ready').is_file():return
    lastwatch=now
    if child is not None and child.returncode!=0:
        print('monitor restart',child.returncode,time.time(),flush=True)
    if PAUSE.exists() or guard.stop.is_set():return
    env=os.environ.copy()
    fds=[fd for fd,p in guard.files]
    env['SPIRE_PARENT_LOCKS']=json.dumps([(fd,str(p)) for fd,p in guard.files])
    env['SPIRE_PARENT_PID']=str(os.getpid())
    with open(CONTROL/'monitor.log','a') as log:
        child=subprocess.Popen(['bash','run.sh','continuous_monitor.py'],pass_fds=fds,env=env,stdout=log,stderr=subprocess.STDOUT)
    atomic(CONTROL/'monitor_pid.json',dict(parent=os.getpid(),pid=child.pid,unix=time.time()))
with ThreadPoolExecutor(1) as pool,ThreadPoolExecutor(1) as writer,open(run/'train.jsonl','a') as log:
    guard.tick()
    submit(start)
    for step in itertools.count(start+1):
        if PAUSE.exists() and done>start:
            guard.request('user pause')
            break
        begin=clock()
        if guard.stop.is_set(): break
        guard.pulse=begin
        data,eps,mark,actor_s=future.result()
        if guard.stop.is_set(): break
        row=epoch(step,begin,data,eps,mark,actor_s,clock()-begin)
        del data
        serialized=json.dumps(row,allow_nan=False)
        print(serialized,file=log,flush=True)
        atomic(run/'progress.json',row)
        done=step
        if writing and writing.done(): writing.result()
        if o.mode=='train' and (step==start+1 or (step-BASE)%args.save_every==0 or (step-BASE)%386==0):
            save(step)
        if (step-BASE)%386==0:
            writing.result()
            guard.tick() if not guard.stop.is_set() else None
            if not guard.stop.is_set():guard.deadline=clock()+int(o.hours*3600)-65
        if step>=start+10 and step%5==0:
            try:monitor_tick()
            except Exception as exc:print('monitor launch issue',repr(exc),flush=True)
        print('round',step,'samples',total,'lag',row['lag_steps'],'kl',round(row['max_kl'],5),
              'rows',row['gpu_rows'],'sps',row.get('recent_sps',row['sps']),
              'actor/learn/wait',*[round(row[k],3) for k in ['actor_s','learn_s','wait_s']])
        if guard.stop.is_set(): break
    if done>start and o.mode=='train': save(done,True)
    if writing: writing.result()
    if future is not None: future.result()
mstop.set()
monitor.join(timeout=2)
if child and child.poll() is None:
    try:child.wait(timeout=12)
    except subprocess.TimeoutExpired:
        child.terminate()
        try:child.wait(timeout=6)
        except subprocess.TimeoutExpired:pass
if o.mode=='smoke':
    assert not list(run.glob('*.pt'))
if done==start: raise RuntimeError('no new step')
atomic(run/f'completion-{start}.json',dict(step=done,reason=guard.reason or 'terminal',unix=time.time(),samples=total))
print('saved' if o.mode=='train' else 'dry benchmark ended; no weights saved',done,total,guard.reason or 'terminal')
