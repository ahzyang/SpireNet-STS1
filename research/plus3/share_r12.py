"""Four-card S49 extension. One optimizer and EMA, no task or loss changes."""
import time, copy
import numpy as np
import torch
from spire1 import s36
from spire1.async_pair import AsyncPair, flat_parameters, SHORT
from spire1.parallel import Worker
from spire1.s49_async import BucketWorker, partition, FINE_LAYOUTS, FINE_WIDTHS
from spire1.amd_frozen import refresh

class Guided(BucketWorker):
    # Only the guided graphs are needed for fixed kick. No teacher fade in this job.
    def __init__(self,net,teacher,args,sample):
        self.teacher=teacher.requires_grad_(False).eval()
        self.factor=torch.ones((),device=next(net.parameters()).device)
        self.guided=True
        self.widths,self.layouts=FINE_WIDTHS,FINE_LAYOUTS
        assert args.micro==self.widths[0]
        shapes=list(zip(self.widths,self.layouts,strict=True))
        Worker.__init__(self,net,args,sample,self.layouts[0],prewarm=shapes[1:])
        with torch.cuda.device(self.device):
            self.bank=[(self.ids,self.graph)]
            for width,layout in shapes[1:]:
                ids=torch.arange(width,device=self.device)
                self.bank.append((ids,self.capture(ids,layout)))
        self.check_storage()

def distribute(order,tiers,k,share=1.0,five=0.0):
    blocks,_,tail=partition(order,tiers,FINE_WIDTHS,0)
    jobs=[(int(width*n),b,t) for b,(width,(n,_)) in enumerate(zip(FINE_WIDTHS,FINE_LAYOUTS))
          for t in range(len(blocks[b]))]
    jobs.sort(reverse=True)
    work=[0]*k
    # Long exceptional observations use the exact eager fallback.
    work[0]=int(tail.size)*230
    idx=[[[] for _ in blocks] for _ in work]
    assigned5=0
    for cost,b,t in jobs:
        if k==4 and five:
            factors=(1.0,1.0,share,five)
            eligible=range(4 if assigned5+FINE_WIDTHS[b]<=4096 else 3)
            r=min(eligible,key=lambda j:(work[j]+cost)/factors[j])
            if r==3:assigned5+=FINE_WIDTHS[b]
        elif k==3 and share!=1.0:
            r=min(range(k),key=lambda j:(work[j]+cost)/(share if j==2 else 1.0))
        else:
            r=min(range(k),key=work.__getitem__)
        idx[r][b].append(t)
        work[r]+=cost
    groups=[[a[ids] for a,ids in zip(blocks,row)] for row in idx]
    sizes=[sum(a.size for a in row) for row in groups]
    sizes[0]+=tail.size
    if sum(sizes)!=len(order): raise ArithmeticError('row mismatch')
    return blocks,groups,sizes,tail

from concurrent.futures import ThreadPoolExecutor

class Queue:
    """Identical per-device order, altering only host and stream dispatch."""
    def __init__(self,w,mode):
        self.w=w
        self.mode=mode
        self.copy_host=torch.empty(8192,pin_memory=True,dtype=torch.long)
        self.ix=torch.empty(8192,device=w.device,dtype=torch.long)
        self.side=torch.cuda.Stream(device=w.device)
        self.original=torch.cuda.current_stream(w.device)
        self.ends=[]
    def prepare(self,blocks,tail):
        w=self.w
        w.grad.zero_()
        w.stats.zero_()
        flat=[a.ravel() for a in blocks]
        if tail is not None:flat.append(tail)
        values=np.concatenate(flat)
        self.copy_host[:len(values)].numpy()[:]=values
        self.ix[:len(values)].copy_(self.copy_host[:len(values)],non_blocking=True)
        self.steps=[]
        pos=0
        for chunk,(buf,g) in zip(blocks,w.bank,strict=True):
            for _ in range(len(chunk)):
                end=pos+len(buf)
                self.steps.append((buf,g,self.ix[pos:end]))
                pos=end
        assert pos+(0 if tail is None else tail.size)==len(values)
        self.tail=self.ix[pos:len(values)]
    def play(self,index):
        buf,g,source=self.steps[index]
        buf.copy_(source)
        g.replay()
    def finish(self):
        if self.tail.numel():
            for ids in self.tail.split(16):
                self.w.accumulate(ids,None)
    def batch(self,blocks,tail):
        self.prepare(blocks,tail)
        for i in range(len(self.steps)):self.play(i)
        self.finish()
def apply_schedule(engine,groups,tail,k,mode):
    if not hasattr(engine,'queues'):
        engine.queues=[Queue(w,mode) for w in engine.workers]
        engine.dispatchers=[ThreadPoolExecutor(1,thread_name_prefix='learner_%d'%i) for i in range(4)]
    qs=engine.queues
    leg=mode in ('legacy','reverse')
    threads=mode in ('threads','threads_side')
    use_side=mode in ('side','threads_side','interleave_side')
    interleaved=mode in ('interleave','interleave_side')
    priority=list(range(k)) if mode=='reverse' else list(reversed(range(k)))
    ticks=[]
    start=time.perf_counter()
    def stamp(i):
        if getattr(engine,'cpu_trace',False): ticks.append((i,round((time.perf_counter()-start)*1000,3)))
    def one(i):
        q=qs[i]
        t=tail if i==0 else None
        with torch.cuda.device(i):
            if leg:q.w.run_blocks(groups[i],q.w.counts,t)
            elif use_side:
                with torch.cuda.stream(q.side):q.batch(groups[i],t)
            else:q.batch(groups[i],t)
            stamp(i)
    if use_side:
        for q in qs[:k]:q.side.wait_stream(q.original)
    if threads:
        flights=[engine.dispatchers[i].submit(one,i) for i in priority]
        for future in flights:future.result()
    elif interleaved:
        def scoped(q):
            if use_side:return torch.cuda.stream(q.side)
            return torch.cuda.device(q.w.device)
        for i in priority:
            with scoped(qs[i]):qs[i].prepare(groups[i],tail if i==0 else None)
        for j in range(max(len(q.steps) for q in qs[:k])):
            for i in priority:
                q=qs[i]
                if j<len(q.steps):
                    with scoped(q):q.play(j)
        for i in priority:
            with scoped(qs[i]):qs[i].finish()
            stamp(i)
    else:
        for i in priority:one(i)
    if use_side:
        for q in qs[:k]:q.original.wait_stream(q.side)
    engine.dispatch_ticks=ticks

class Multi(AsyncPair):
    def __init__(self,nets,teachers,args,sample,ema,actors,verify):
        self.args=args
        self.verify=verify
        self.actors=actors
        self.source=flat_parameters(ema)
        self.targets=[flat_parameters(x) for x in actors]
        self.pace=self.helper=self.current=self.publish_pending=None
        self.single=self.solo_overlap=False
        self.bucketed=self.wide_learner=True
        self.workers=[]
        for i,(net,teacher) in enumerate(zip(nets,teachers,strict=True)):
            t=time.monotonic()
            with torch.cuda.device(i):
                cfg=copy.copy(args)
                if i==3: cfg.envs=16   # lean scratch for the sampler, only its assigned 4096 or fewer rows
                self.workers.append(Guided(net,teacher,cfg,sample))
                torch.cuda.synchronize()
                print('learner',i,'ready',round(time.monotonic()-t,2),'s, peak MiB',torch.cuda.max_memory_reserved(i)//2**20)
        self.k=len(nets)
        assert self.k==4
        self.scratch={k:torch.empty_like(v,device="cpu",pin_memory=True) for k,v in self.workers[3].data.items()}
        self.worker=self.workers[0]
        self.streams=[torch.cuda.current_stream(i) for i in range(self.k)]
        self.snap=torch.empty_like(self.source,device='cpu',pin_memory=True)
        self.weights=[w.weights for w in self.workers]
        self.grads=[w.grad for w in self.workers]
        self.stats=[w.stats for w in self.workers]
        self.counts=[w.counts for w in self.workers]
        self.adv=[w.data['adv'] for w in self.workers]
        self.proof=None

    @torch.no_grad()
    def snapshot(self):
        # Actor is idle when called. The online weights are frozen at p2 until next handoff.
        self.snap.copy_(self.worker.weights)
        for model,dst in zip(self.actors,self.targets,strict=True):
            with torch.cuda.device(dst.device):
                dst.copy_(self.snap,non_blocking=True)
                refresh(model)
        for dst in self.targets: torch.cuda.current_stream(dst.device).synchronize()

    def accept(self,sample):
        t=time.monotonic()
        self.sample=sample
        self.mb=0
        self.timing=[]
        for i,w in enumerate(self.workers[:3]):
            with torch.cuda.device(i):
                for key,dst in w.data.items():
                    if i and key=='adv': continue
                    dst.copy_(sample[key],non_blocking=True)
        self.current=(sample['_tiers'],time.monotonic()-t)
        self.rows=[0]*self.k
        self.tokens=[0]*self.k
        self.first=True
        self.post5=0

    def bucket_minibatch(self,order,tiers,counts):
        self.mb+=1
        # Original pre-p2 path. After p2 physical 5 can learn on its own network while its actor replays.
        post=self.mb>self.args.publish_after
        fifth=self.args.five_share if post else 0.0
        k=4 if (not post or fifth) else 3
        streams=self.streams[:k]
        profile=getattr(self,'trace',False)
        def stamp():
            if profile:
                pack.append([s.record_event(torch.cuda.Event(enable_timing=True)) for s in streams])
        pack=[]
        stamp()
        blocks,groups,sizes,tail=distribute(order,tiers,k,getattr(self.args,'actor_share',1.0),fifth)
        if post and k==4:self.post5+=sizes[3]
        w=self.worker
        if self.first:
            # normalize() has just run on the entire rollout in AsyncPair.learn.
            torch.cuda.nccl.broadcast(self.adv[:3],streams=self.streams[:3])
            self.norm_adv=w.data["adv"].cpu()
            self.first=False
        if k==4:
            # Remap this shard's indices into compact per-batch storage on physical 5.
            original=groups[3]
            rows=np.concatenate([b.ravel() for b in original])
            assert len(rows)==sizes[3] and len(rows)<=4096
            index=torch.from_numpy(rows)
            selector=np.arange(len(rows),dtype=np.int64)
            pos=0
            remapped=[]
            for b in original:
                remapped.append(selector[pos:pos+b.size].reshape(b.shape))
                pos+=b.size
            groups[3]=remapped
            with torch.cuda.device(3):
                for key,dst in self.workers[3].data.items():
                    src=self.norm_adv if key=='adv' else self.sample[key]
                    staging=self.scratch[key][:len(rows)]
                    torch.index_select(src,0,index,out=staging)
                    dst[:len(rows)].copy_(staging,non_blocking=True)
        w.counts.copy_(counts)
        stamp()
        torch.cuda.nccl.broadcast(self.weights[:k],streams=streams)
        torch.cuda.nccl.broadcast(self.counts[:k],streams=streams)
        stamp()
        apply_schedule(self,groups,tail,k,getattr(self,'schedule','legacy'))
        for r in range(k):
            self.rows[r]+=sizes[r]
            self.tokens[r]+=sum(a.size*n for a,(n,_) in zip(groups[r],FINE_LAYOUTS))
        stamp()
        torch.cuda.nccl.reduce(self.grads[:k],streams=streams)
        torch.cuda.nccl.reduce(self.stats[:k],streams=streams)
        stamp()
        if profile:
            self.timing.append((pack,sizes,[[len(a) for a in group] for group in groups],int(tail.size)))
        scores=w.stats.tolist()
        if self.verify and (self.proof is None or (post and not hasattr(self,'verified_share'))):
            # Replay identical training rows once on device zero without taking an optimizer step.
            combined=w.grad.clone()
            global_stats=w.stats.clone()
            if k==4: groups[3]=original
            assert np.array_equal(np.sort(np.concatenate([a.ravel() for row in groups for a in row]+[tail])),np.sort(order))
            w.run_blocks(blocks,counts,tail)
            cosine=float(torch.nn.functional.cosine_similarity(w.grad,combined,dim=0))
            rel=float(torch.linalg.vector_norm(w.grad-combined)/torch.linalg.vector_norm(w.grad))
            dl=float((w.stats[:8]-global_stats[:8]).abs().max())
            audit=dict(grad_cos=cosine,rel_l2=rel,loss_max_abs=dl,rows=sizes)
            if not post:self.proof=audit
            else:
                self.verified_share=True
                self.proof['post_p2']=audit
            print('same-batch verification',audit)
            if not (cosine>.9999 and rel<.003 and dl<2e-4): raise ArithmeticError('parallel validation failed')
            w.grad.copy_(combined)
            w.stats.copy_(global_stats)
        self.assisted+=sum(sizes[1:])
        n=sum(a.size for a,(s,_) in zip(blocks,FINE_LAYOUTS) if s<=SHORT[0])
        return scores,n,len(order)-tail.size-n,int(tail.size)

    def learn(self,ema,opt,sample):
        result=super().learn(ema,opt,sample)
        rows=sum(result[k] for k in ('short_rows','wide_rows','dynamic_rows'))
        if rows!=sum(self.rows) or min(self.rows)<=0: raise ArithmeticError(self.rows)
        for w in self.workers[1:]: w.check_storage()
        if self.timing:
            for s in self.streams:s.synchronize()
            result["profile"]=[dict(rows=sizes,blocks=layout,tail=tail,
                    ms=[[round(a.elapsed_time(b),3) for a,b in zip(prev,nxt)] for prev,nxt in zip(pack,pack[1:])])
                    for pack,sizes,layout,tail in self.timing]
        self.sample=None
        return dict(result,post5_rows=self.post5,trained_rows=rows,gpu_rows=self.rows,gpu_tokens=self.tokens,phase=1,kick_factor=1.0)
