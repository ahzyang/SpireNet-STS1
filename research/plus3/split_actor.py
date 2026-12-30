"""Concurrent replay of the two original S49 152-row actor groups. One environment, same uniforms."""
import torch, numpy as np
from spire1.rollout import RolloutGraphs,actor_order
class SplitActor:
    def __init__(self,models,sample,check=False):
        self.same=check
        self.packs=[]
        for model in models:
            device=next(model.parameters()).device
            with torch.cuda.device(device):
                g=RolloutGraphs(model,304,sample,extended=True,s49=True,compact=True,bucket_actor=True)
                torch.cuda.synchronize()
                stream=torch.cuda.Stream(device=device,priority=-1)
                self.packs.append((g,stream))
        assert len(self.packs)==2
        self.y=torch.empty((304,3),device='cpu',pin_memory=True)
        self.out=torch.empty_like(self.y,device='cpu')
        self.packed_draws=0
        self.fast=self.slow=self.wide=self.long_draws=0
        self.checked=0

    @torch.no_grad()
    def draw(self,x,m,u,counts,options,tokens=None):
        assert len(x)==304 and tokens is None
        order=actor_order(counts,options)
        # Long half stays on the dedicated actor. Short half runs on its own high priority stream.
        for (g,stream),start in zip(self.packs,(152,0),strict=True):
            sl=slice(start,start+152)
            ids=order[sl]
            g.order_host[:152].numpy()[:]=ids
            with torch.cuda.stream(stream):
                g.order_gpu[:152].copy_(g.order_host[:152],non_blocking=True)
                for tmp,src,dst in zip(g.inputs,(x,m,u),(g.x,g.m,g.u),strict=True):
                    tmp.copy_(src,non_blocking=True)
                    torch.index_select(tmp,0,g.order_gpu[:152],out=dst)
                self.y[sl].copy_(g._replay(counts[ids].max(),options[ids].max(),None),non_blocking=True)
        for _,s in self.packs:s.synchronize()
        self.out.numpy()[order]=self.y.numpy()
        if self.same and self.checked<4:
            single=self.packs[0][0].draw(x,m,u,counts,options,tokens)
            if not torch.equal(self.out,single):
                raise ArithmeticError('split actor decisions/logp/value mismatch')
            self.checked+=1
            if self.checked==4:print('Verified 1216 split actor decisions, logp, value against original')
        self.fast=sum(g.fast for g,_ in self.packs)
        self.slow=sum(g.slow for g,_ in self.packs)
        self.wide=sum(g.wide for g,_ in self.packs)
        self.long_draws=sum(g.long_draws for g,_ in self.packs)
        return self.out
