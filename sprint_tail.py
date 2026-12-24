"""Exact-shape FP32 policy replay for long singleton tails in a greedy GPU panel."""
from collections import Counter
import torch
from spire1.model import policy_mask

def shape_on_gpu(x,m):
    # Match Spire1.encode and compact exactly, including the committed legal mask.
    def count(i,j,stride):
        return (x[:,i:j:stride]>0).sum()
    entities=(2+count(993,1253,52)+count(1253,1313,6)+count(17,22,1)+count(322,706,6)
              +count(706,898,2)+count(32,112,2)
              +x[:,112:322].reshape(15,14).abs().sum(1).gt(0).sum()
              +(x[:,1313:1697:2].reshape(3,64)>0).any(1).sum())
    return torch.stack([entities,policy_mask(x,m).sum(1)[0]])

class Tail:
    """No rounding or padding to a nearby shape. Eager on infrequent layouts."""
    def __init__(self,net):
        self.net=net
        self.counts=Counter()
        self.bank={}
        self.hits=0
        self.shape_graph=None
        self.saved=0

    def capture(self,f):
        stream=self.stream
        main=torch.cuda.current_stream()
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            for _ in range(2):f()
            g=torch.cuda.CUDAGraph()
            with torch.cuda.graph(g,stream=stream,pool=self.pool):
                y=f()
        main.wait_stream(stream)
        return g,y

    def __call__(self,x,m):
        assert x.is_cuda and m.is_cuda and not torch.is_grad_enabled()
        if len(x)!=1:return self.net(x,m,actor_only=True)
        if self.shape_graph is None:
            self.stream=torch.cuda.Stream()
            self.pool=torch.cuda.graph_pool_handle()
            self.x=x.clone()
            self.m=m.clone()
            self.shape_graph,self.shape=self.capture(lambda:shape_on_gpu(self.x,self.m))
        else:
            self.x.copy_(x)
            self.m.copy_(m)
        self.shape_graph.replay()
        layout=tuple(self.shape.tolist())
        assert 2<=layout[0]<=240 and 0<layout[1]<=146
        self.counts[layout]+=1
        if layout not in self.bank and self.counts[layout]>=6 and len(self.bank)<16:
            g,v=self.capture(lambda:self.net(self.x,self.m,layout,actor_only=True)['logits'])
            self.bank[layout]=(g,v)
        if layout not in self.bank:
            return self.net(x,m,actor_only=True)
        g,v=self.bank[layout]
        g.replay()
        self.hits+=1
        return dict(logits=v)

    def summary(self):
        return dict(singletons=sum(self.counts.values()),replays=self.hits,graphs=len(self.bank))

@torch.inference_mode()
def benchmark():
    import json,time,numpy as np,warnings
    from sprint19 import RUN,OUT,ABC,log,protect,read,save,SHA
    from spire1 import evaluate as ev
    folder=OUT/'1010000000'
    sample=next(ep for ep in map(json.loads,(folder/'plus1_1010000000.jsonl').open('rb')) if ep['truncated'])
    path=RUN/'curve-1010000000.pt'
    assert read(folder/'result.json')['sha256']==SHA(path)
    env=ev.native.Env()
    env.reset(sample['seed'],10,False,'ironclad')
    obs=[];masks=[];actual=[]
    for i,a in enumerate(sample['actions']):
        if i>=1200 and (i<1392 or i%19==0):
            obs.append(env.observe().copy())
            masks.append(env.mask().copy())
            actual.append(a)
        assert env.step(a)
    with protect('tail-bench'),warnings.catch_warnings():
        warnings.filterwarnings('ignore',message=r'.*HIPBLAS_STATUS_NOT_SUPPORTED.*',category=UserWarning)
        net,ck=ev.restore(path,'cuda')
        x=torch.tensor(np.stack(obs),device='cuda')
        m=torch.tensor(np.stack(masks),device='cuda')
        assert m.dtype in (torch.bool,torch.uint8)
        tail=Tail(net)
        base=lambda x,m:net(x,m,actor_only=True)
        def run(f):
            vals=[]
            torch.cuda.synchronize()
            start=time.monotonic()
            for a,b in zip(x.split(1),m.split(1)):
                l=f(a,b)['logits']
                vals.append(l.clone())
                l.argmax(-1).item()
            out=torch.cat(vals)
            torch.cuda.synchronize()
            return out,time.monotonic()-start
        for i in range(4):base(x[i:i+1],m[i:i+1])
        ref,a=run(base)
        test,b=run(tail)
        assert torch.equal(ref,test),'FP32 mismatch'
        assert ref.argmax(1).tolist()==actual
        hot,c=run(tail)
        assert torch.equal(ref,hot)
        result=dict(seed=sample['seed'],frames=len(x),device=str(x.device),logits_identical=True,
                    baseline_s=a,first_s=b,steady_s=c,speedup=a/c,**tail.summary())
        save(OUT/'tail_benchmark.json',result)
        log(result)
if __name__=='__main__':
    from sprint19 import OLD,base
    with base.locked(OLD/'checkpoints/amd19-gpu0.lock'):benchmark()
