"""R12 continuation to Plus with a three-pass shared combat Transformer. CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,time,sys,copy
from pathlib import Path
import torch
from spire1.model import Spire1
from spire1.expansion_state import identical
from spire1.env import ENGINE
from spire1 import turn
ROOT=Path(__file__).resolve().parent
PREV=ROOT.with_name('spirenet-5090x4-2345-20261227')
PREV_PLAN='4a00eb78d4d444bd79a8472693f077ce09b369ea3bb5deeb3757efa0e1dec363'
OR=ROOT/'origin'
PREV_RUN=PREV/'continuous'
PREV_CTL=PREV/'continuous_ctl'
BASE_REF=18539
TEACHER='72f22c6c94043cb6c13eb9f35e640f49895cc6d462b850fe7c8c64cb233dcf9e'
OLD='ffe57ad298881dbb78d6e45f9166b5b6db16b71656ab86c3eec4e3a10ddfe43d'
SIZE='19m-plus3'
NOLD=189
NALL=224
def js(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def save_json(p,r):
    q=p.with_suffix('.tmp')
    q.write_text(json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
    os.link(q,p);q.unlink()
def require_source(c):
    a=c['args']
    assert c['job_mode']=='train' and c['step']>=BASE_REF+386*60 and c['samples']==c['step']*77824
    assert c['engine']==ENGINE and c['kick_release'] is None and c['course']['focus'] and not c['course']['high']
    assert a['size']=='19m-ref' and a['teacher_sha256']==TEACHER and not a['text'] and a['run']=='continuous'
    assert (a['five_share'],a['actor_share'],a['kick_pi'],a['kick_v'],a['publish_after'])==(.28,.4,1.5,.5,2)
    assert a['bf16'] and a['s49'] and a['kl_feedback'] and not a['episode_aux'] and a['phase']==1 and a['envs']==304 and a['horizon']==256
    old=c['optimizer']
    g,=old['param_groups']
    assert g['params']==list(range(NOLD)) and len(old['state'])==NOLD and g['fused'] and 0.25<=g['rollout_lr_cap']<=1
    assert all(r['step'].item()==g['ema_steps'] for r in old['state'].values())
def build(c):
    require_source(c)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(432)
        plus=Spire1(SIZE)
    assert plus.turn.depth==3 and not plus.turn.bypass
    names=list(plus.named_parameters())
    assert len(names)==NALL and all((i>=NOLD)==k.startswith('turn.') for i,(k,v) in enumerate(names))
    assert sum(v.numel() for _,v in names)==19687465 and sum(v.numel() for v in plus.turn.parameters())==240563
    old=c['optimizer'];g,=old['param_groups']
    # Keep the one original parameter group and the same learning rate for every tensor.
    # IDs for new tensors are appended, with no moments until their first update.
    q=dict(c,args=dict(c['args'],size=SIZE,plus_start=c['step'],plus_start_ema=g['ema_steps'],plus_plan='shared-lr',loop_depth=3),
           optimizer=dict(state=old['state'],param_groups=[dict(g,params=list(range(NALL)))]))
    for tag in ('model','ema'):
        assert tuple(c[tag])==tuple(k for k in plus.state_dict() if not k.startswith('turn.'))
        q[tag]={**c[tag],**{'turn.'+k:v.clone() for k,v in plus.turn.state_dict().items()}}
    return q
def public_test():
    # Synthetic public layouts to check old/new score identity. No simulator, no evaluation seeds.
    x=torch.zeros(12,1761);m=torch.zeros(12,146,dtype=torch.bool)
    x[:,5]=10
    x[:6,7]=1
    x[:,6]=torch.tensor([0,0,0,0,0,0,1,5,6,7,2,3])
    x[:,17]=1;x[:,18]=2
    x[:,32]=1;x[:,112]=1;x[:,706]=1;x[:,898]=30
    for j in range(2):
        x[:,993+52*j]=j+1;x[:,994+52*j]=torch.arange(12)+5+j
        x[:,1253+6*j]=j+1;x[:,1257+6*j]=1
        x[:,322+6*j]=1;x[:,323+6*j]=1+j
    m[:6,[0,1,5,6,50,55,75,80]]=True
    m[6:,[81,82,145]]=True
    return x,m
def verify(c,q):
    require_source(c)
    net=Spire1(SIZE).eval();ref=Spire1('19m-ref').eval()
    assert [k for k,v in net.named_parameters()][:NOLD]==[k for k,v in ref.named_parameters()]
    assert q['args']==dict(c['args'],size=SIZE,plus_start=c['step'],plus_start_ema=c['optimizer']['param_groups'][0]['ema_steps'],plus_plan='shared-lr',loop_depth=3)
    for k in c:
        if k not in ('optimizer','model','ema','args'):identical(c[k],q[k],k)
    assert len(q['optimizer']['state'])==NOLD
    opt=torch.optim.AdamW(net.parameters(),fused=True)
    opt.load_state_dict(q['optimizer'])
    for i,(name,p) in enumerate(net.named_parameters()):
        if i>=NOLD:assert p not in opt.state
        else:
            identical(c['optimizer']['state'][i],opt.state[p],name)
            assert opt.state[p]['exp_avg'].shape==p.shape
    for k,v in c['optimizer']['param_groups'][0].items():
        if k!='params':identical(v,opt.param_groups[0][k],k)
    x,m=public_test()
    ticks=[]
    hook=net.turn.qkv.register_forward_hook(lambda *args:ticks.append(1))
    with torch.no_grad():
        for tag in ('model','ema'):
            ref.load_state_dict(c[tag],strict=True);net.load_state_dict(q[tag],strict=True)
            for k,v in c[tag].items():identical(v,q[tag][k],k)
            for k in net.turn.state_dict():identical(q['model']['turn.'+k],q['ema']['turn.'+k],k)
            assert all(torch.isfinite(v).all() for v in net.state_dict().values())
            z=ref(x,m);u=net(x,m)
            for k in ('logits','legal','value_logits','value'):assert torch.equal(z[k],u[k]),k
            assert torch.equal(z['logits'],net(x,m,actor_only=True)['logits'])
    hook.remove()
    assert len(ticks)==12 and not torch.cuda.is_initialized()
    net.train();net.zero_grad(set_to_none=True)
    z=net(x,m)
    (z['logits'][:6,0].mean()-z['logits'][:6,1].mean()+z['logits'][6:,81].mean()-z['logits'][6:,82].mean()+z['turn_outcomes'].mean()).backward()
    norms={k:float(g.weight.grad.norm()) for k,g in zip(('combat','target','build','route'),(net.turn.final[-1],net.turn.pair.score,net.turn.memory.build[-1],net.turn.memory.route[-1]))}
    assert all(v>0 for v in norms.values()),norms
    return dict(optimizer_preserved=NOLD,new_tensors=NALL-NOLD,new_params=240563,params=19687465,
        old_and_ema_equal=True,synthetic_states=12,model_calls=4,qkv_calls=len(ticks),initial_head_grad=norms)
def migration(probe=False):
    torch.set_num_threads(3)
    os.umask(0o077)
    assert sha(PREV_CTL/'plan.json')==sha(OR/'original.plan.json')==PREV_PLAN
    if probe:path=PREV_RUN/'latest.pt'
    else:
        h=js(OR/'handoff.json')
        path=OR/'resume.pt'
        assert sha(path)==h['resume_sha']
    c=torch.load(path,map_location='cpu',weights_only=True)
    q=build(c)
    if not probe:
        dst=OR/'plus3.pt'
        assert not dst.exists()
        tmp=OR/'plus3.partial'
        with tmp.open('wb') as f:
            torch.save(q,f);f.flush();os.fsync(f.fileno())
        q=torch.load(tmp,map_location='cpu',weights_only=True)
    proof=verify(c,q)
    proof.update(step=c['step'],samples=c['samples'],ema=c['optimizer']['param_groups'][0]['ema_steps'],probe=probe,unix=time.time())
    if not probe:
        assert c['step']==h['step'] and c['samples']==h['samples'] and c['episodes']==h['episodes']
        original=torch.load(OR/'policy.pt',map_location='cpu',weights_only=True)
        identical(c['ema'],original['ema'],'bridge')
        tmp.replace(dst);proof.update(sha=sha(dst),source=h['resume_sha'])
        save_json(OR/'migration.json',proof)
    print(json.dumps(proof))
if __name__=='__main__':
    assert sys.argv[1:] in (['--probe'],['--migrate'])
    migration(sys.argv[1]=='--probe')
