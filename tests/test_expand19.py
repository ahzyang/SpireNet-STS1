"""CPU coverage. The optional integration test reads published assets and never saves model updates."""
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn

import amd19
import expand19
from spire1 import turn
from spire1.async_pair import flat_step
from spire1.expand import ExpandedTurn, gradient_metrics
from spire1.expansion_state import UPDATES, validate
from spire1.model import Spire1


class Expansion(unittest.TestCase):
    def test_boundaries(self):
        for plan in ("joint","staged"):
            for n in (0,99,100,499,500):
                g = dict(turn_start=UPDATES,expand_plan=plan)
                out = [turn.multiplier(dict(g,turn_role=k),UPDATES+n) for k in ("lower","top","turn")]
                self.assertEqual(out,[.25 if plan=="joint" or n>=500 else 0,
                                      1 if plan=="joint" or n>=100 else 0,3 if n<500 else 1.5])

    def test_flat_frozen_storage_and_optimizer(self):
        # Exercise both transitions and serialization with real AdamW updates.
        p = [nn.Parameter(torch.ones(2)) for _ in range(3)]
        weights = torch.nn.utils.parameters_to_vector(p).detach()
        grad = torch.ones_like(weights)
        torch.nn.utils.vector_to_parameters(weights,p)
        for i,v in enumerate(p):
            v.grad=grad[i*2:i*2+2]
        avg=weights.clone()
        opt=torch.optim.AdamW([dict(params=[v],turn_role=k,turn_start=0,ema_steps=0,expand_plan="staged")
                               for v,k in zip(p,("lower","top","turn"))])
        args=SimpleNamespace(s49=True,lr=1e-4,ema=.9985)
        for n in range(501):
            grad.fill_(1.)
            flat_step(weights,grad,avg,opt,args,[0.]*8,1.)
            for i,v in enumerate(p):
                self.assertEqual(v.grad.data_ptr(),grad[2*i:].data_ptr())
                if n<(500,100,0)[i]:
                    self.assertNotIn(v,opt.state)
                    self.assertTrue(torch.equal(v,torch.ones_like(v)))
            if n==149:
                opt.load_state_dict(opt.state_dict())
        self.assertEqual([int(opt.state[v]['step']) for v in p],[1,401,501])

    def test_routing_padding_and_singletons(self):
        torch.manual_seed(233)
        head=ExpandedTurn(32,3)
        scores=torch.randn(4,3,32)
        keep=torch.tensor([[1,1,0],[1,1,1],[1,1,1],[1,0,0]],dtype=torch.bool)
        has=keep.clone()
        x=torch.randn(4,5,32)
        ids=torch.tensor([[0,1,86,222,180]]).repeat(4,1)
        active=torch.tensor([[True,True,True,True,False]]).repeat(4,1)
        obs=torch.zeros(4,8)
        obs[:,6]=torch.tensor([9,8,5,9])
        obs[:,7]=torch.tensor([1,0,0,1])
        def forward():
            return head.corrections(scores,keep,scores,scores,has,x,ids,active,obs)[0]
        self.assertTrue(torch.equal(forward(),torch.zeros(4,3)))
        with torch.no_grad():
            for layer in (head.pair.score,head.memory.build[-1],head.memory.route[-1]):
                layer.weight.normal_()
            first=forward()
            self.assertTrue((first[:3,:2].abs().sum(1)>0).all())
            self.assertTrue((first[~keep]==0).all() and (first[3]==0).all())
            x[1,3]+=100  # no route information in shop readout
            x[2,2]+=100  # no inventory information in route readout
            x[:,4]+=100  # padding
            self.assertTrue(torch.equal(first,forward()))
            has[0]=False
            self.assertEqual(float(forward()[0].abs().sum()),0.)

    def test_amd_recipe(self):
        args=SimpleNamespace(run="plus",micro=384,updates=2,publish_after=2,allocator_mib=8192,
                             expanded=True,expanded_size="19m-plus3",bf16_bootstrap=True,
                             bucket_actor=True,**{k:k!="amd_attention" for k in amd19.TRIALS})
        cmd=amd19.amd_recipe(args,Path("checkpoints/plus/latest.pt"))
        self.assertEqual(cmd[cmd.index("--size")+1],"19m-plus3")
        self.assertIn("--focus10",cmd)
        self.assertIn("--wide-learner",cmd)
        self.assertNotIn("--a20-mix",cmd)
        self.assertNotIn("--confidence-mode",cmd)
        # Parse the genuine CLI until the first device check. No GPU access.
        from spire1 import train
        with patch.object(sys,"argv",["spire1.train",*cmd]), patch.object(torch.version,"hip","mock"), \
             patch("spire1.devices.ALLOWED",(0,)), \
             patch("spire1.amd_windows.verify",side_effect=RuntimeError("device boundary")):
            with self.assertRaisesRegex(RuntimeError,"device boundary"):
                train.main(amd_solo=True)

    def test_legacy_and_migrated_runs_do_not_mix(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(sys,"argv",["amd19","train","--expanded","--run","missing","--updates","2"]), \
                 patch.object(amd19.base,"ROOT",Path(tmp)),patch.dict(os.environ,{}), \
                 patch("os.chdir"),patch("sys.stderr"),patch.object(amd19,"train") as train:
                with self.assertRaises(SystemExit):
                    amd19.main()
                train.assert_not_called()
                self.assertFalse((Path(tmp)/"checkpoints"/"missing").exists())

    @unittest.skipUnless(os.getenv("PLUS_CPU_TEST"), "Set PLUS_CPU_TEST to a fresh expanded run name")
    def test_1b_in_memory_update(self):
        from spire1 import amd_frozen, amd_fusion, s36
        from spire1.s49_pair import part_loss
        from spire1.train import restore
        from spire1.precision import enable_bf16_residual
        from spire1.packed_save import freeze
        torch.set_num_threads(4)
        run=Path("checkpoints")/os.environ["PLUS_CPU_TEST"]
        ck=torch.load(run/"latest.pt",map_location="cpu",weights_only=True)
        net=validate(ck).train()
        net.load_state_dict(ck["model"])
        frozen=ck["optimizer"]["param_groups"][0]["expand_plan"]=="staged"
        self.assertEqual(ck["samples"],1000038400)
        teacher,_=restore("downloads/teacher-3800085888.pt")
        teacher.requires_grad_(False)
        actor,_=restore(run/"policy.pt")
        actor.requires_grad_(False)
        enable_bf16_residual(actor)
        amd_fusion.enable(actor)
        amd_frozen.prepare(teacher,actor,teacher_cache=True,bf16_cache=True)
        x,m=expand19.panel(expand19.TRAJECTORY)
        with torch.no_grad(),torch.autocast("cpu",dtype=torch.bfloat16,cache_enabled=False):
            res=actor(x[:16],m[:16],(128,80),actor_only=True)
            self.assertTrue(torch.isfinite(res['logits'][m[:16]]).all())
        args=SimpleNamespace(s49=True,lr=2.25e-5,ema=.9985,bf16=False,kick_pi=1.5,kick_v=.5)
        opt=torch.optim.AdamW(turn.groups(net))
        opt.load_state_dict(ck["optimizer"])
        weights=torch.nn.utils.parameters_to_vector(net.parameters()).detach()
        torch.nn.utils.vector_to_parameters(weights,net.parameters())
        avg=torch.nn.utils.parameters_to_vector(actor.parameters()).detach()
        grad=torch.zeros_like(weights)
        pos=0
        for v in net.parameters():
            v.grad=grad[pos:pos+v.numel()].view_as(v)
            pos+=v.numel()
        # Real public observations, synthetic targets. No experience or steps committed.
        for xx,mm in zip(x.split(16),m.split(16)):
            with torch.no_grad():
                out=net(xx,mm)
                acts=out["logits"].argmax(1)
                lp=s36.rollout_dist(out["logits"],mm,xx,True).log().gather(1,acts[:,None])[:,0]
            ones=torch.ones(len(xx))
            d=dict(obs=xx,legal=mm,action=acts,adv=ones,logp=lp,ret=ones,known=ones,
                   resolved=ones,win_y=ones,floor_y=ones,hp_y=ones*.6)
            scores=part_loss(net,teacher,d,torch.full((4,),float(len(x))),args,1.,(128,80))
            self.assertTrue(torch.isfinite(scores).all())
        metrics=gradient_metrics(net.turn)
        self.assertTrue(all(v>0 for v in metrics.values()),metrics)
        print("CPU test only:",net.size,metrics,flush=True)
        flat_step(weights,grad,avg,opt,args,scores.tolist(),.25)
        self.assertTrue(torch.isfinite(weights).all())
        self.assertEqual(torch.equal(net.project.weight,ck['model']['project.weight']),frozen)
        self.assertTrue(net.turn.memory.route[-1].weight.abs().sum()>0)
        # Fixture counters in RAM only. Exercise the exact packed writer layout after AdamW renumbers IDs.
        fixture=freeze(dict(ck,optimizer=opt.state_dict(),model=net.state_dict(),
                            step=ck['step']+1,samples=ck['samples']+77824),lean=True)
        validate(fixture)
        fixture["optimizer"]["param_groups"][0]["turn_start"]+=1
        with self.assertRaises(ValueError):
            validate(fixture)
