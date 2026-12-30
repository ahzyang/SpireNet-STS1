"""Two bounded PPO updates for the requested exact terminal count. Never starts the main controller."""
from exact_plan import *
import copy, math, threading, fcntl, statistics, subprocess
from types import SimpleNamespace as NS
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import training_limits
from guard_shared import Guard,PHYSICAL,UUIDS
assert sys.argv[1:] in (['--verify-only'],['--train-exact'])
verify=sys.argv[1]=='--verify-only'
os.umask(0o077)
if not verify:
    check()
    parent=parent_checkpoint()
    assert not (WD/'PAUSE').exists() and not (RUN/'DRAIN').exists()
    assert not (RUN/'checkpoint.json').exists() and not (RUN/'train.jsonl').exists()
    lease=(WD/'exact_training.lock').open('a')
    fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert not (RUN/'latest.pt').exists()
    source=main.RUN/f'resume-{ORIGINAL}.pt'
    assert sha(source)==parent['hashes'][source.name]
    guard=Guard(str(RUN.relative_to(ROOT)),3600)
else:
    verify_parent()
    assert not os.environ.get('CUDA_VISIBLE_DEVICES')
    source=main.RUN/f'resume-{(BASE+68*EVERY)*ROWS}.pt'
    assert sha(source)==js(main.WD/f'archive-{BASE+68*EVERY}.json')['hashes'][source.name]
import torch,numpy as np
from spire1.train import Actor,Course,Spire1,ENGINE,restore,finish_publication
from spire1 import amd_fusion,amd_frozen,s36
from spire1.precision import enable_bf16_residual
from share_r12 import Multi
from split_actor import SplitActor
from spire1.fast import lengths
from _solo_lengths import lengths as native_lengths
if not verify:guard.configure(torch)
tp=T
digest=sha
ck=torch.load(source,map_location='cpu',weights_only=True)
start,total,count=ck['step'],ck['samples'],ck['episodes']
assert ck['job_mode']=='train' and start*ROWS==total
assert start==(BASE+68*EVERY if verify else START)
if not verify:assert total==ORIGINAL and ck['optimizer']['param_groups'][0]['ema_steps']==parent['ema_steps']
course=Course(ck['course'])
args=NS(**ck['args'])
assert (args.size,args.teacher_sha256,ck['engine'],ck['kick_release'])==('19m-plus3',digest(tp),ENGINE,None)
assert (args.horizon,args.envs,args.batch,args.epochs,args.micro)==(256,304,8192,1,384)
assert (args.kick_pi,args.kick_v,args.publish_after,args.acting_weights)==(1.5,0.5,2,'online')
assert args.loop_depth==3 and args.plus_start==BASE and args.plus_start_ema==E0 and args.plus_plan=='shared-lr'
assert args.kl_feedback and args.s49 and args.critic_audit and args.fine_buckets and args.bf16 and args.bf16_cache and args.bf16_residual
assert course.weights()=={10:1.0} and args.confidence_mode=='fixed' and not args.episode_aux
assert (args.actor_share,args.five_share,args.dispatch)==(.40,.28,'interleave')
assert args.bf16_bootstrap and args.solo_host and args.fast_rollout and args.training_seed_offset==1500000000
assert args.learner_mib<=8192 and args.gpu_mib<=8192
assert sha(tp)==REF['teacher'] and args.teacher==str(tp)
o=NS(run=str(RUN.relative_to(ROOT)),mode='train',schedule=args.dispatch,from_plus=False,resume=True)
args.run=o.run
args.resume=str(source)
assert {k for k,v in vars(args).items() if v!=ck['args'][k]}<={'run','resume'}

class Counted:
    def __init__(self,env,n):
        self.env=env; self.n=n;self.calls=0;self.stepped=0
    def step(self,actions):
        assert actions.shape==(self.n,)
        e=self.env.step(actions)
        assert not e
        self.calls+=1
        self.stepped+=len(actions)
        return e
    def __getattr__(self,k):
        return getattr(self.env,k)

class PartialInference:
    # The existing dual-GPU graph always consumes 304 observations.
    # Replicate one valid input for the spare lanes only. No padded action is passed to an environment.
    def __init__(self,backend,pin=True):
        self.backend=backend;self.pin=pin;self.calls=0
        self.store=None
    def draw(self,x,m,u,counts,options,tokens=None):
        assert len(x)==len(m)==len(u)==len(counts)==len(options)==96 and tokens is None
        if self.store is None:
            self.store=[torch.empty((304,*v.shape[1:]),dtype=v.dtype,pin_memory=self.pin) for v in (x,m,u)]
        for dst,src in zip(self.store,(x,m,u)):
            dst[:96].copy_(src)
            dst[96:].copy_(src[0].expand_as(dst[96:]))
        def pad(v):
            v=np.asarray(v)
            return np.concatenate([v,np.repeat(v[:1],208)])
        out=self.backend.draw(*self.store,pad(counts),pad(options),tokens)
        assert tuple(out.shape)==(304,3)
        self.calls+=1
        return out[:96]
    def __getattr__(self,name):return getattr(self.backend,name)

def narrow(learning,n):
    # Keep the CUDA graph backing allocations fixed and restrict live indices and normalization.
    assert n==SHORT
    for w in learning.workers[:3]:
        for k,v in list(w.data.items()):
            assert len(v)==ROWS
            w.data[k]=v.narrow(0,0,n)
            assert v.data_ptr()==w.data[k].data_ptr()
    learning.adv=[w.data['adv'] for w in learning.workers]
    assert all(len(x)==n for x in learning.adv[:3])

if verify:
    torch.set_num_threads(2)
    model=Spire1(args.size,args.text)
    model.load_state_dict(ck['model']);model.load_state_dict(ck['ema'])
    assert len(ck['optimizer']['state'])==224 and not torch.cuda.is_initialized()
    class Echo:
        def draw(self,x,m,u,c,l,tokens=None):
            assert len(c)==len(l)==len(m)==304
            return torch.stack([x[:,0],m[:,0].float(),u],1)
    x=torch.arange(96,dtype=torch.float32).reshape(-1,1)
    m=torch.ones(96,1,dtype=torch.bool)
    u=torch.rand(96);zero=np.zeros(96,dtype=np.int32)
    v=PartialInference(Echo(),False).draw(x,m,u,zero,zero)
    assert torch.equal(v[:,0],x[:,0]) and torch.equal(v[:,-1],u)
    z=NS(workers=[NS(data=dict(adv=torch.zeros(ROWS))) for _ in range(4)])
    narrow(z,SHORT)
    assert len(z.adv[-1])==ROWS
    dummy=np.zeros((96,1761),dtype=np.float32);mask=np.zeros((96,146),dtype=bool)
    assert [len(q) for q in native_lengths(dummy,mask)]==[96,96]
    assert not torch.cuda.is_initialized()
    print('CPU-only check passed. Checkpoint and layout read; 96 valid lanes, 24576 training indices. No actor, game, CUDA or optimizer update.')
    sys.exit(0)

# The network setup below is byte-for-byte from the original continuation.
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
def actor_group(n,band_step):
    cfg=copy.copy(args);cfg.envs=n
    obj=Actor(cfg,band_step+args.training_seed_offset,course)
    assert len(obj.env.groups)==1 and obj.env.groups[0][0]==n
    proxy=Counted(obj.env.groups[0][1],n)
    obj.env.groups=[(n,proxy)]
    return obj,proxy
# Never select environments by outcomes. The identical first 96 lanes continue without a reset.
tail,c96=actor_group(96,START)
other,c208=actor_group(208,START+1)
actor=copy.copy(tail)
actor.env=copy.copy(tail.env)
actor.env.groups=tail.env.groups+other.env.groups
actor.args=args
actor.rng.manual_seed(args.seed+start*31337)
assert actor.rng is tail.rng and len(tail.env.groups)==1
assert 96*513<100000000 and 208*257<100000000
assert [n for n,e in actor.env.groups]==[96,208]
sample=(torch.from_numpy(actor.env.obs.copy()),torch.from_numpy(actor.env.mask.copy()).bool())
assert tuple(sample[0].shape)==(304,1761)
for cnt in (96,304):
    v=tuple(t[:cnt] for t in sample)
    assert all(np.array_equal(a,b) for a,b in zip(lengths(*v),native_lengths(v[0].numpy(),v[1].numpy())))
actor.acquire_obs=lambda:torch.empty((256,304,1761),pin_memory=True)
tail.acquire_obs=lambda:torch.empty((256,96,1761),pin_memory=True)
fast=Multi(nets,teachers,args,sample,ema,actors,verify=False)
guard.tick()
fast.schedule=o.schedule
with torch.cuda.device(3):
    actor.fast=SplitActor(actors,sample,check=True)
    tail.fast=PartialInference(actor.fast)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
print('Guarded 304 + 96 terminal graphs ready in',round(time.monotonic()-guard.start,2),'s',flush=True)
assert len(audit_history)==50
window=deque(audit_history,maxlen=50)
clock=time.monotonic
ts=clock()
active=course.clock
fast.trace=False
def safe():
    guard.tick()
    assert not (WD/'DRAIN').exists() and not (WD/'PAUSE').exists()
    assert (main.WD/'PAUSE').is_file() and js(main.WD/'NO_EVAL')['target']==TARGET
    assert js(main.WD/'current.json')['phase']=='paused'
    assert not (main.RUN/'DRAIN').exists() and not (RUN/'DRAIN').exists()
def collect(obj,version,mark):
    begin=clock()
    with torch.cuda.device(3):
        data,eps,_=obj.collect(actors[0],version)
    return data,eps,mark,clock()-begin
def publish_tail():
    global future,mark2
    assert future is None
    mark2=pg['ema_steps']
    fast.snapshot()
    future=pool.submit(collect,tail,START,mark2)
def diag(m,n):
    rows=m['trained_rows']
    assert rows==sum(m['gpu_rows'])==min(n,m['minibatches']*8192)
    assert (rows==n or m['kl_stop']) and m['max_kl']>=-1e-5
    assert sum(m['critic_audit'][f'act{i}_rows'] for i in (1,2,3))==rows
    window.append((rows,int(m['kl_stop'])))
    vv=list(window)
    if all(sum(x[0] for x in h)<.95*25*ROWS for h in (vv[:25],vv[25:])) or all(sum(x[1] for x in h)>=3 for h in (vv[:25],vv[25:])):
        (RUN/'DRAIN').touch()
        guard.request('KL/row utilization audit')
        raise RuntimeError('KL audit hold')
def host(obj):
    if torch.is_tensor(obj):return obj.detach().to('cpu',copy=True)
    if isinstance(obj,dict):return {k:host(v) for k,v in obj.items()}
    if isinstance(obj,tuple):return tuple(host(v) for v in obj)
    if isinstance(obj,list):return [host(v) for v in obj]
    return obj
def save_to(name,data):
    dest=RUN/name
    assert not dest.exists()
    tmp=RUN/(name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(data,f)
        f.flush();os.fsync(f.fileno())
    tmp.replace(dest)

safe()
future=None
initial_ema=pg['ema_steps']
started=time.time()
logrows=[]
with ThreadPoolExecutor(1) as pool:
    fast.snapshot()
    first=pool.submit(collect,actor,START,initial_ema)
    for i,(step,nrows) in enumerate(((FULL,ROWS),(LAST,SHORT))):
        safe()
        data,eps,mark,actor_s=(first if i==0 else future).result()
        safe()
        before=pg['ema_steps']
        assert 0<=before-mark<=8 and tuple(data['obs'].shape)==(nrows,1761)
        assert all(data[k].shape[0]==nrows for k in s36.FIELDS)
        assert len(data['_tiers'])==nrows
        assert c96.calls==256*(i+1) and c208.calls==256
        assert c96.stepped+c208.stepped==samples_at(step)-ORIGINAL
        assert all(e['ascension']==10 for e in eps)
        if i==1:
            assert tail.fast.calls==257 and future is not None
            assert before-mark==max(0,logrows[0]['minibatches']-2)
            narrow(fast,SHORT)
            # Verify the short update's four-GPU reduction against the same-batch solo replay.
            fast.verify=True
        fast.accept(data)
        if not i:fast.publish_pending=publish_tail
        t=clock()
        metrics=fast.learn(ema,opt,data)
        finish_publication(fast)
        learn=clock()-t
        assert pg['ema_steps']-before==metrics['minibatches'] and len(opt.state)==224
        if not i:assert future is not None and mark2-initial_ema==min(2,metrics['minibatches'])
        diag(metrics,nrows)
        count+=len(eps)
        total+=nrows
        assert total==samples_at(step)
        assert not course.ingest(eps,active+clock()-ts,step)
        course.snapshot_due()
        if i==1:
            assert fast.proof is not None
            if metrics['minibatches']>2:assert 'post_p2' in fast.proof
            metrics['verification']=fast.proof
        rec=dict(**metrics,step=step,actor_rows=nrows,active_envs=nrows//256,horizon=256,
                 samples=total,episodes=count,completed=len(eps),won=sum(int(e['won'] and not e['truncated']) for e in eps),
                 cuts=sum(int(e['truncated']) for e in eps),physical=PHYSICAL,actor_gpu_physical=[5,4],
                 actor_s=actor_s,learn_s=learn,published_step=mark,pre_step=before,ema_steps=pg['ema_steps'],lag_steps=before-mark,
                 unix=time.time(),
                 max_allocated_mib=[torch.cuda.max_memory_allocated(j)//2**20 for j in range(4)],
                 max_reserved_mib=[torch.cuda.max_memory_reserved(j)//2**20 for j in range(4)])
        json.dumps(rec,allow_nan=False)
        logrows.append(rec)
        print('Updated',step,total,'rows',nrows,metrics['trained_rows'],'minibatches',metrics['minibatches'],'lag',before-mark,'max KL',metrics['max_kl'],'LR',metrics['lr_scale'],flush=True)
        del data
safe()
assert total==TARGET and c96.stepped==49152 and c208.stepped==53248
assert sum(q['actor_rows'] for q in logrows)==102400 and len(logrows)==2
assert pg['ema_steps']==initial_ema+sum(q['minibatches'] for q in logrows)
extra=dict(start_step=START,start_samples=ORIGINAL,source_sha=sha(source),target=total,
           groups=[96,208],vec_calls=[c96.calls,c208.calls],stepped=[c96.stepped,c208.stepped],seed_update_ids=[START+args.training_seed_offset,START+1+args.training_seed_offset],
           update_rows=[ROWS,SHORT],sample_offset=total-LAST*ROWS,initial_ema=initial_ema,final_ema=pg['ema_steps'],
           schedule=o.schedule,five_share=args.five_share,actor_share=args.actor_share,profile='exact_terminal_5440',
           base_plan=PRIOR,supplement=sha(WD/'plan.json'),start_unix=started)
state=host(dict(args=vars(args),engine=ENGINE,model=net.state_dict(),ema=ema.state_dict(),optimizer=opt.state_dict(),
        step=LAST,samples=TARGET,episodes=count,rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(0),recent=[],
        kick_release=None,course=course.state(),audit_history=list(window),job_mode='train',exact_count=extra))
policy={k:state[k] for k in ['args','engine','ema','step','samples','episodes','course','exact_count']}
save_to(f'resume-{TARGET}.pt',state)
save_to(f'policy-{TARGET}.pt',policy)
os.link(RUN/f'resume-{TARGET}.pt',RUN/'latest.pt')
with (RUN/'train.jsonl').open('x') as stream:
    for r in logrows:print(json.dumps(r,allow_nan=False),file=stream)
    stream.flush();os.fsync(stream.fileno())
atomic(RUN/'progress.json',logrows[-1],True)
atomic(RUN/'manifest.json',extra,True)
safe()
atomic(RUN/'checkpoint.json',dict(terminal=True,step=LAST,samples=TARGET,ema_steps=pg['ema_steps'],unix=time.time(),
       ending='Exact user-requested count. No further publication or automatic resume.',physical=PHYSICAL,uuid=UUIDS),True)
print('Exact trained terminal committed',TARGET,'calls',c96.calls,c208.calls,'total extra',c96.stepped+c208.stepped,flush=True)
