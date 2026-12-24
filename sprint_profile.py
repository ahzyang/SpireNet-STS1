"""Isolated ROCm graph replays before updates. No optimizer or RNG advancement."""
from collections import Counter
import json,statistics
import torch
from spire1 import s49_async as learn,rollout as act
from plan19_eval import save

def timing(g):
    # Warm up, then record three independent runs without overlap with another stream.
    g.replay()
    spans=[]
    for _ in range(3):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(3):g.replay()
        b.record()
        b.synchronize()
        spans.append(a.elapsed_time(b)/3)
    return round(statistics.median(spans),4)

def install(mode,out):
    original=act.ACTOR_BUCKETS
    # Retain 152 rows per graph and a stable order. Only reduce unused padding.
    options=((48,16),(56,16),(64,16),(64,32),(72,32),(80,40),(88,40),(96,40),(112,64),(128,80))
    if mode=='tuned':act.ACTOR_BUCKETS=options
    data=dict(mode=mode,learner=[],actor=[],original=original)
    cost=out/'gpu_graph_ms.json'
    previous=__import__('json').loads(cost.read_bytes()) if cost.exists() else None
    if previous and not (out/'first_gpu_graph_ms.json').exists():
        (out/'first_gpu_graph_ms.json').write_bytes(cost.read_bytes())
        if (out/'replays.json').exists():(out/'first_replays.json').write_bytes((out/'replays.json').read_bytes())
    learner_init=learn.BucketWorker.__init__
    actor_init=act.RolloutGraphs.__init__
    block_call=learn.BucketWorker.run_blocks
    replay=act.RolloutGraphs._replay
    counts=Counter()
    def init_worker(self,*args,**kwargs):
        learner_init(self,*args,**kwargs)
        torch.cuda.synchronize()
        with torch.no_grad(),torch.random.fork_rng(devices=[0]):
            for shape,(ids,g),(_,h) in zip(self.layouts,self.bank,self.independent,strict=True):
                self.grad.zero_()
                data['learner'].append(dict(shape=shape,batch=len(ids),guided=timing(g),solo=timing(h)))
            self.grad.zero_()
            self.stats.zero_()
        self.check_storage()
        save(cost,data)
    def init_actor(self,*args,**kwargs):
        actor_init(self,*args,**kwargs)
        torch.cuda.synchronize()
        with torch.no_grad(),torch.random.fork_rng(devices=[0]):
            for shape,(g,_) in self.graphs.items():
                data['actor'].append(dict(shape=shape,batch=len(self.x),ms=timing(g)))
        if mode=='tuned':
            speed={z['shape']:z['ms'] for z in data['actor']}
            chosen=tuple(l for l in options if l in original or speed[l]<.985*speed[next(t for t in original if t[0]>=l[0] and t[1]>=l[1])])
            if previous and previous['mode']==mode:
                chosen=tuple(tuple(shape) for shape in previous['selected'])
            self.layouts=act.ACTOR_BUCKETS=chosen
        data['selected']=self.layouts
        save(cost,data)
        print('Profiled GPU layouts',self.layouts,flush=True)
    def blocks(self,groups,*args,**kwargs):
        for i,g in enumerate(groups):counts['learn'+str(i)]+=len(g)
        return block_call(self,groups,*args,**kwargs)
    def draw(self,n,a,tokens):
        for l in self.layouts:
            if n<=l[0] and a<=l[1]:
                counts['actor'+str(l)]+=1
                counts['draws']+=1
                counts['tokens']+=int(l[0])
                counts['old_same_order_tokens']+=int(next(k[0] for k in original if n<=k[0] and a<=k[1]))
                break
        if counts['draws']%8192==0:save(out/'replays.json',dict(counts))
        return replay(self,n,a,tokens)
    learn.BucketWorker.__init__=init_worker
    learn.BucketWorker.run_blocks=blocks
    act.RolloutGraphs.__init__=init_actor
    act.RolloutGraphs._replay=draw
