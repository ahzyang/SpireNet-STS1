"""Single-card, GPU-only A10 Plus experiment. Run from this worktree with the ROCm Python."""
import os,sys,json,time,threading,ctypes,shutil,hashlib,subprocess,gc,math
from pathlib import Path
from contextlib import ExitStack,contextmanager,closing
from datetime import datetime
import training19 as base
import amd19,expand19
from plus19 import copy_new
from plan19_eval import save
os.chdir(base.ROOT)
os.environ.update(SPIRE_PUBLIC_GPUS='0',TORCH_BLAS_PREFER_HIPBLASLT='1',OMP_WAIT_POLICY='PASSIVE',
                  OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONUTF8='1')
OLD=Path(os.environ.get('SPIRE_AMD_BASE',base.ROOT.parent/'SpireNet-STS1-19M-633M')).resolve()
ABC=OLD/'results/abc_1b_1050'
OUT=base.ROOT/'results/sprint12h'
RUN=base.ROOT/'checkpoints/a10_plus1'
OUT.mkdir(parents=True,exist_ok=True)
SHA=expand19.digest
def read(p):return json.loads(p.read_bytes())
def log(*msg):print(datetime.now().astimezone().isoformat(timespec='seconds'),*msg,flush=True)
def paused():return (RUN/'DRAIN').exists() or (OUT/'STOP').exists()
def left():return read(OUT/'clock.json')['deadline']-time.time()

@contextmanager
def protect(label):
    import torch
    from spire1.amd_windows import verify,ADL,ram
    with ExitStack() as stack:
        stack.enter_context(base.locked(RUN.parent/'amd19-gpu0.lock'))
        if RUN.exists(): stack.enter_context(base.locked(RUN/'training.lock'))
        verify(1)
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.cuda.set_per_process_memory_fraction(8192*2**20/torch.cuda.get_device_properties(0).total_memory,0)
        gpu=stack.enter_context(closing(ADL()))
        before=gpu.read()
        log(label,before,ram())
        if before['free_mib']<9842 or before['edge_c']>=78 or (before['hotspot_c'] or 0)>=95:raise RuntimeError('GPU headroom')
        done=threading.Event()
        folder=OUT/label
        folder.mkdir(exist_ok=True)
        t=threading.Thread(target=amd19.monitor,args=(folder,gpu,done,time.monotonic(),None),daemon=True)
        t.start()
        try:yield
        finally:
            done.set()
            t.join()

def compare_gpu(src,dst,panel_path):
    import torch
    from spire1.model import Spire1
    from spire1.expansion_state import verify_initial,identical
    net=verify_initial(src,dst).eval().cuda()
    ref=Spire1('19m-ref').eval().cuda()
    x,m=expand19.panel(panel_path)
    x,m=x.cuda(),m.cuda()
    with torch.inference_mode():
        for key in ('model','ema'):
            ref.load_state_dict(src[key])
            net.load_state_dict(dst[key])
            for xx,mm in zip(x.split(16),m.split(16)):
                a=ref(xx,mm)
                b=net(xx,mm)
                c=net(xx,mm,actor_only=True)
                for k in a:identical(a[k],b[k],key+'.'+k)
                for k in c:identical(a[k],c[k],'actor.'+k)
    return dict(size=net.size,plan='staged',samples=dst['samples'],rounds=dst['step'],
                optimizer_steps=dst['optimizer']['param_groups'][0]['ema_steps'],
                old_parameters=sum(p.numel() for p in ref.parameters()),parameters=sum(p.numel() for p in net.parameters()),
                adam_states=len(dst['optimizer']['state']),gpu_equal_states_per_model=len(x),
                device=str(x.device),card=torch.cuda.get_device_name(0),engine=dst['engine'],
                checked=['model','ema','AdamW','course','rng','cuda_rng','actor','policy','critic','aux'])
def prepare():
    from plus19 import copy_new
    import plan19_eval as pe
    assert not RUN.exists() and read(ABC/'done.json')['paused'] and read(ABC/'verified.json')['verified_pairs']==15
    assert shutil.disk_usage(OUT).free>12*2**30
    pyd,=(OLD/'build').glob('sts_env*.pyd')
    copy_new(pyd,Path('build')/pyd.name)
    from spire1.expansion_state import DIGEST
    files=OLD/'results/share_1b/assets'
    for src,dst,digest in [(OLD/base.ASSETS[1],base.ASSETS[1],base.META['files'][1]['sha256']),
          (files/expand19.DEFAULT.name,expand19.DEFAULT,DIGEST),
          (files/expand19.TRAJECTORY.name,expand19.TRAJECTORY,expand19.PANEL),
          (files/pe.ARCHIVE.name,pe.ARCHIVE,pe.SHA)]:
        copy_new(src,dst,digest)
        assert SHA(dst)==digest
    RUN.parent.mkdir(exist_ok=True)
    for key in pe.PANELS:pe.reference(key)
    with protect('migration'):
        expand19.compare=compare_gpu
        sys.argv=['expand19.py','prepare','--run',RUN.name,'--depth','1','--plan','staged']
        expand19.main()
    assert read(RUN/'inheritance.json')['gpu_equal_states_per_model']==96
    log('Verified GPU initialization',read(RUN/'inheritance.json'))
def train(mode):
    import torch
    torch.set_float32_matmul_precision('highest')
    resume=mode=='resume'
    assert not (RUN/'KICK_RELEASE').exists() and not (OUT/'STOP').exists()
    assert (RUN/'DRAIN').exists()==resume
    if resume:
        last=amd19.tail(RUN/'amd_sessions.jsonl')
        assert last['paused'] and last['stop']*base.ROWS==amd19.tail(RUN/'train.jsonl')['steps']
        assert SHA(RUN/'latest.pt')==read(OUT/'resume_check.json')['sha256']
        assert left()>420
        mode='tuned'
    run=read(RUN/'inheritance.json')
    assert run['gpu_equal_states_per_model']==96 and run['plan']=='staged'
    fast=mode!='smoke'
    args=['amd19.py','train','--run',RUN.name,'--expanded','--allocator-mib','8192',
        '--micro','384' if fast else '128','--bf16-bootstrap','--bucket-actor','--amd-fusion',
        '--teacher-cache','--bf16-cache','--a10-curve','--kick-pi','1.5']
    if resume:args+=['--resume-paused']
    hook=None
    if not fast:
        assert not (RUN/'train.jsonl').exists() and run['initial_sha256']==SHA(RUN/'latest.pt')
        args+=['--updates','2','--timeout','480']
    else:
        import sprint_profile
        import sprint_eval
        assert left()>90
        sprint_profile.install(mode,OUT)
        args+=['--fine-buckets','--seconds',str(int(left()))]
        hook=sprint_eval.hook
    sys.argv=args
    log('Launching',args)
    amd19.main(curve_hook=hook)
    session=amd19.tail(RUN/'amd_sessions.jsonl')
    if not fast:
        assert session['start']==12850 and session['stop']==12852 and session['pre']==125315
        assert session['post']>125315 and not session['retries']
        assert all(math.isfinite(amd19.tail(RUN/'train.jsonl')['expand_grad_'+k]) for k in ['combat','target','build','route'])
        save(OUT/'smoke.json',session)
    log('Validated',session)

def main(action):
    with base.locked(OLD/'checkpoints/amd19-gpu0.lock'):
        if action=='prepare':prepare()
        elif action in ('smoke','fast','tuned','resume'):train(action)
        elif action=='final':
            import sprint_eval
            with protect('endpoint'):sprint_eval.final()
        else:raise ValueError(action)
if __name__=='__main__':
    sys.modules['sprint19']=sys.modules[__name__]
    main(sys.argv[1])
