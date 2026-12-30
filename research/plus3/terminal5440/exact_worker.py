"""Child receives leases from the training job for monitoring. Paused evaluation acquires its own locks."""
from exact_eval import *
import eval_guard_shared as eg
import stat,fcntl
role,step,physical,work,attempt=sys.argv[1:]
physical=int(physical);step=int(step)
assert physical in (2,3,4,5) and attempt.isdigit()
os.umask(0o077)
os.chdir(ROOT)
assert role=='end' and step==LAST
assert (WD/'PAUSE').is_file() and js(RUN/'checkpoint.json')['terminal']
assert js(RUN/'checkpoint.json')['samples']==TARGET
check(role)
out=case(role,step)
lock=js(out/'models.json')
assert lock['step']==step and lock['role']==role and lock['protocol_sha']==sha(WD/'plan.json') and lock['program_sha']==verify_programs()
ARM=tuple(lock['arms'])
WEIGHTS=lock['files']
STEPS=lock['samples']
todo=list(map(int,work.split(',')))
assert all(0<=i<band(role)[1]//BATCH for i in todo)
if role=='end':assert all(i%4+2==physical for i in todo)
eg.isolate(physical)
class MonitorGuard(eg.Guard):
    def lock(self,p):
        inherited={path:int(fd) for fd,path in json.loads(os.environ['SPIRE_PARENT_LOCKS'])}
        fd=inherited[str(p)]
        assert stat.S_ISREG(os.fstat(fd).st_mode) and os.path.samestat(os.fstat(fd),p.lstat())
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        self.files.append((fd,p))
    def check(self,initial=False):
        if not active():raise RuntimeError('parent stopped or user pause')
        super().check(initial)
if role=='dev':
    eg.LIMITS=[1280]
    eg.MIN_FREE_START=5120
    eg.MIN_FREE_RUNNING=2200
    Guard=MonitorGuard
else:Guard=eg.Guard
a={2:64,3:76,4:100,5:120}[physical]
os.sched_setaffinity(0,range(a,a+8))
guard=Guard(out/('gpu%d'%physical),duration=3*3600)
import torch
from spire1 import evaluate
from spire1.model import policy_mask
from spire1.env import native
guard.configure(torch)
assert sha(Path(native.__file__))==EXT and evaluate.ENGINE==ENGINE
assert 'TORCH_ALLOW_TF32_CUBLAS_OVERRIDE' not in os.environ or os.environ['TORCH_ALLOW_TF32_CUBLAS_OVERRIDE']!='1'
assert not torch.backends.cuda.matmul.allow_tf32
nets={}
for arm in ARM:
    guard.tick()
    path=ROOT/WEIGHTS[arm]
    assert sha(path)==lock['sha'][arm]
    n,c=evaluate.restore(path,'cuda:0')
    assert c['samples']==STEPS[arm] and c['args']['hero']=='ironclad' and not c['args']['text']
    assert n.size==('4m-ref' if arm=='teacher' else ('19m-plus3' if arm=='new' else '19m-ref'))
    if arm=='new':assert n.turn.depth==3 and not n.turn.bypass
    assert all(p.dtype==torch.float32 and p.device.type=='cuda' and p.device.index==0 for p in n.parameters())
    assert not n.training and all(torch.equal(v.cpu(),c['ema'][k]) for k,v in n.state_dict().items())
    nets[arm]=n.requires_grad_(False)
    del c
print('FP32 EMA locked',physical,torch.__version__,time.time())
def one(i,arm):
    start=time.monotonic()
    f=result(out,i,arm)
    ids=group(role,i)
    if f.exists():
        d=js(f)
        assert d['physical'] in (2,3,4,5) and d['arm']==arm and d['model_sha']==lock['sha'][arm] and [int(r['seed']) for r in d['episodes']]==ids
        return
    good=torch.ones((),dtype=torch.bool,device='cuda:0')
    def predict(x,m):
        guard.tick()
        assert x.is_cuda and m.is_cuda and x.dtype==torch.float32 and not torch.is_autocast_enabled('cuda')
        raw=nets[arm](x,m,actor_only=True)
        mask=policy_mask(x,m)
        z=raw['logits']
        assert z.dtype==torch.float32 and z.shape==mask.shape
        good.logical_and_(mask.any(1).all() & (raw['legal']==mask).all() & torch.where(mask,z.isfinite(),z.isneginf()).all())
        return raw
    # Evaluation uses public observations, standard committed masks and no anti-stall overrides.
    eps=evaluate.play(predict,ids,'ironclad',10,'cuda:0',cap=4096,greedy=True,final_act=False,guard=False)
    assert len(eps)==BATCH and bool(good.item())
    records=[]
    for ep,sd in zip(eps,ids,strict=True):
        act=bytes(int(x) for x in ep['actions'])
        assert ep['seed']==sd and ep['ascension']==10 and not ep['final_act']
        assert len(act)==ep['steps'] and 0<len(act)<=4096 and max(act)<146
        cut=bool(ep['truncated'])
        if cut:assert len(act)==4096
        win=bool(ep['won'] and not cut)
        records.append(dict(seed=str(sd),won=int(win),cut=int(cut),act=int(ep['act']),floor=int(ep['floor']),
           steps=len(act),actions=act.hex(),sha=hashlib.sha256(act).hexdigest(),potions=int(ep['potions_used'])))
    atomic(f,dict(physical=physical,arm=arm,block=i,precision='FP32',model_sha=lock['sha'][arm],protocol=lock['protocol_sha'],
          episodes=records,seconds=time.monotonic()-start,unix=time.time()),True)
with torch.inference_mode():
    seq=0
    for i in todo:
        k=i%len(ARM)
        for arm in ARM[k:]+ARM[:k]:
            guard.tick()
            one(i,arm);seq+=1
            atomic(guard.run/'progress.json',dict(block=i,arm=arm,attempt=attempt,completed=seq,unix=time.time(),
                peak_allocated_mib=torch.cuda.max_memory_allocated()//2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()//2**20))
            print('done',physical,i,arm,time.time(),flush=True)
for arm,net in nets.items():
    c=torch.load(ROOT/WEIGHTS[arm],weights_only=True,map_location='cpu')
    assert all(torch.equal(v.cpu(),c['ema'][k]) for k,v in net.state_dict().items())
atomic(guard.run/('success-%s.json'%attempt),dict(physical=physical,attempt=attempt,blocks=todo,complete=True,checked_ema=True,unix=time.time(),torch=torch.__version__),True)
print('complete',physical,flush=True)
