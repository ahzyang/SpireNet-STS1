"""CPU-only end-of-training readback, accounting both update and actual environment counts."""
from exact_plan import *
import fcntl,math
assert sys.argv[1:]==['--commit']
os.umask(0o077)
assert not os.environ.get('CUDA_VISIBLE_DEVICES')
lock=(WD/'exact_training.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
check()
prior=parent_checkpoint()
assert not (RUN/'DRAIN').exists()
import torch
from spire1.train import restore
torch.set_num_threads(2)
c=js(RUN/'checkpoint.json')
rp=RUN/f'resume-{TARGET}.pt'
pp=RUN/f'policy-{TARGET}.pt'
assert rp.samefile(RUN/'latest.pt')
assert c['step']==LAST and c['samples']==TARGET and c['terminal']
model,state=restore(rp)
policy=torch.load(pp,map_location='cpu',weights_only=True)
early=torch.load(main.RUN/f'policy-{ORIGINAL}.pt',map_location='cpu',weights_only=True)
for k in ('args','engine','step','samples','episodes','course','exact_count'):
    assert policy[k]==state[k]
assert (state['step'],state['samples'])==(LAST,TARGET)
assert state['engine']==ENGINE and state['kick_release'] is None and state['job_mode']=='train'
assert state['course']['focus'] and not state['course']['high']
assert {k for k,v in state['args'].items() if v!=early['args'][k]}<={'run','resume'}
x=state['exact_count']
assert x==js(RUN/'manifest.json') and x['source_sha']==prior['hashes'][f'resume-{ORIGINAL}.pt']
assert x['sample_offset']==TARGET-LAST*ROWS==-53248
assert x['stepped']==[49152,53248] and x['vec_calls']==[512,256]
assert x['update_rows']==[77824,24576] and x['start_samples']==ORIGINAL
assert x['initial_ema']==prior['ema_steps'] and x['final_ema']==c['ema_steps']
assert x['five_share']==.28 and x['actor_share']==.4 and x['schedule']=='interleave'
assert len(state['audit_history'])==50
assert model.turn.depth==3 and not model.turn.bypass
assert state['ema'].keys()==policy['ema'].keys()==state['model'].keys()==early['ema'].keys()
for k,v in state['ema'].items():
    assert torch.equal(v,policy['ema'][k]) and torch.equal(v,model.state_dict()[k])
    assert torch.isfinite(v).all() and torch.isfinite(state['model'][k]).all()
changed=sum(not torch.equal(t,early['ema'][k]) for k,t in state['ema'].items())
assert changed>0
model.load_state_dict(state['model'],strict=True)
opt=torch.optim.AdamW(model.parameters(),fused=True)
opt.load_state_dict(state['optimizer'])
assert len(opt.state)==224 and len(opt.param_groups)==1
g=opt.param_groups[0]
assert g['ema_steps']==c['ema_steps'] and .25<=g['rollout_lr_cap']<=1
for i,(k,t) in enumerate(model.named_parameters()):
    assert (i>=189)==k.startswith('turn.')
    z=opt.state[t]
    assert z['step'].item()==g['ema_steps']-(E0 if i>=189 else 0)
    assert t.shape==z['exp_avg'].shape==z['exp_avg_sq'].shape
    assert torch.isfinite(z['exp_avg']).all() and torch.isfinite(z['exp_avg_sq']).all() and (z['exp_avg_sq']>=0).all()
rows=[json.loads(s) for s in (RUN/'train.jsonl').read_text().splitlines()]
assert len(rows)==2 and rows[-1]==js(RUN/'progress.json')
n=ORIGINAL;ema=prior['ema_steps'];active=prior['trained'];stops=prior['kl_stops'];episodes=early['episodes']
for i,(r,expected) in enumerate(zip(rows,(ROWS,SHORT),strict=True)):
    n+=expected
    assert r['actor_rows']==r['active_envs']*r['horizon']==expected
    assert r['step']==FULL+i and r['samples']==n and r['pre_step']==ema
    assert r['trained_rows']==sum(r['gpu_rows'])==min(expected,r['minibatches']*8192)
    assert r['trained_rows']==expected or r['kl_stop']
    assert r['kl_feedback'] and r['publish_after']==2 and r['kick_pi']==1.5 and r['kick_v']==.5
    assert r['physical']==[2,3,4,5] and r['actor_gpu_physical']==[5,4] and all(z>0 for z in r['gpu_rows'])
    assert 0<=r['lag_steps']==ema-r['published_step']<=8
    assert all(f<=limit for f,limit in zip(r['max_allocated_mib'],[3584,3200,3712,3584]))
    ema+=r['minibatches'];active+=r['trained_rows'];stops+=int(r['kl_stop']);episodes+=r['completed']
    assert ema==r['ema_steps'] and episodes==r['episodes']
proof=rows[-1]['verification']
for a in [proof]+([proof['post_p2']] if rows[-1]['minibatches']>2 else []):
    assert a['grad_cos']>.9999 and a['rel_l2']<.003 and a['loss_max_abs']<2e-4
assert n==TARGET and n-ORIGINAL==sum(x['stepped']) and ema==c['ema_steps']==g['ema_steps']
assert episodes==state['episodes'] and not torch.cuda.is_initialized()
summary=dict(step=LAST,samples=n,terminal=True,training_end=c['unix'],trained=active,kl_stops=stops,ema_steps=ema,
   optimizer_states=len(opt.state),active_changes=changed,extra_rows=n-ORIGINAL,extra_trained=active-prior['trained'],
   extra_minibatches=ema-prior['ema_steps'],source_sha=x['source_sha'],source_step=START,offset=x['sample_offset'],
   hashes={f.name:sha(f) for f in (rp,pp)},physical=c['physical'],short_proof=proof,plan=sha(WD/'plan.json'))
f=WD/'terminal-audit.json'
if f.exists():assert js(f)==summary
else:atomic(f,summary,True)
if not (WD/'PAUSE').exists():
    atomic(WD/'PAUSE',dict(user_requested_sample_count=TARGET,last_step=LAST,unix=time.time(),no_training_resume=True),True)
else:assert js(WD/'PAUSE')['last_step']==LAST
if not (WD/'current.json').exists():atomic(WD/'current.json',dict(phase='paused',step=LAST,samples=n,unix=time.time()),True)
print('CPU readback OK',json.dumps(summary))
