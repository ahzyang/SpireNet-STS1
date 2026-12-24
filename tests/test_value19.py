"""Offline checks only. No optimizer steps and no GPU or game evaluations."""
import sys
import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import numpy as np
import torch
import amd19
import value19 as lab
import value19_eval as ev
from spire1 import s36
from spire1.episode_aux import EpisodeReservoir, auxiliary


class LabTests(unittest.TestCase):
    def test_plan(self):
        self.assertEqual(lab.MARKS[-1],1100042240)
        tasks=list(lab.tasks(("ctrl","v0")))
        self.assertEqual(sum(x[0]=="train" for x in tasks),6)
        self.assertFalse(any("delayed" in t for t in tasks))
        self.assertEqual(sum(x[0]=="validation" for x in tasks),5)
        self.assertEqual(sum(x[0]=="dev" for x in tasks),10)

    def test_launcher_options_without_training(self):
        for arm,value in lab.ARMS.items():
            with tempfile.TemporaryDirectory() as tmp,patch.object(lab.base,"ROOT",Path(tmp)), \
                    patch.object(lab.base,"assets") as fetch,patch.object(amd19,"train") as train, \
                    patch.object(sys,"argv",["amd19.py",*lab.recipe(arm,lab.MARKS[0])]), \
                    patch.dict(os.environ):
                cwd=Path.cwd()
                try:
                    amd19.main()
                finally:
                    os.chdir(cwd)
                fetch.assert_called_once_with(teacher_only=True)
                args=train.call_args.args[0]
                args.updates=2
                recipe=amd19.amd_recipe(args,"latest.pt")
                self.assertEqual(float(recipe[recipe.index("--kick-v")+1]),value)
                self.assertIn("--critic-audit",recipe)
                self.assertEqual("--episode-aux" in recipe,arm=="delayed")

    def test_fragment_and_reset(self):
        q=EpisodeReservoir(2,42)
        x=np.zeros((3,2,9),np.float32)
        x[:,:,4]=1
        x[:,:,3]=2
        end=np.zeros((3,2),bool)
        won=end.copy()
        cut=end.copy()
        floor=np.full((3,2),51)
        self.assertEqual(q.collect(x,end,cut,won,floor),[])
        x[:,:,4]=3
        x[:,:,3]=49
        end[1,:]=True
        cut[1,0]=True
        won[1,1]=True
        buf=q.collect(x,end,cut,won,floor)
        self.assertEqual(len(buf),2)
        self.assertEqual(sorted(r[0][4] for r in buf),[1,3])
        self.assertTrue(all(r[1]==1 for r in buf))
        self.assertEqual(sorted(r[2] for r in buf),[.04,.98])
        self.assertTrue(all(list(d)==[3] for d in q.pending))
        self.assertEqual(len(q.collect(x,end,cut,won,floor)),1)

    def test_auxiliary_gradient(self):
        model=SimpleNamespace(encode=lambda x:(x[:,None,:],),win=torch.nn.Linear(4,1),floor=torch.nn.Linear(4,1))
        value=auxiliary(model,[(np.ones(4,np.float32),1.,.7)],"cpu")
        g=torch.autograd.grad(value,model.win.weight)[0]
        self.assertTrue(torch.isfinite(g).all() and (g<0).all())

    def test_stats_and_gradients(self):
        centers=torch.tensor([0.,1.,2.])
        class Net:
            def value_dist(self,y):
                return torch.eye(3)
        net=Net()
        net.centers=centers
        def compute(kv,audit=True):
            logits=torch.tensor([[.4,.1,.1],[.2,.3,.5],[.4,.1,.2]],requires_grad=True)
            pi=torch.zeros(3,2,requires_grad=True)
            v=logits.softmax(1)@centers
            x=torch.zeros(3,10)
            x[:,4]=torch.arange(1,4)
            x[:,6]=9
            # These outputs are siblings, not functions of the value logits.
            z=dict(value_logits=logits,value=v,logits=pi,pwin_logit=v.detach(),
                   floors_pred=v.detach(),hp_pred=v.detach())
            d=dict(obs=x,legal=torch.ones(3,2,dtype=torch.bool),adv=torch.tensor([1.,-1.,1.]),
                   logp=torch.full((3,),-np.log(2)),action=torch.zeros(3,dtype=torch.long),
                   ret=torch.arange(3.),known=torch.tensor([0.,1.,1.]),win_y=torch.tensor([0.,0.,1.]),
                   floor_y=torch.zeros(3),hp_y=torch.zeros(3),resolved=torch.ones(3))
            t=dict(value=torch.tensor([.2,.8,1.5]),logits=torch.ones(3,2))
            a=SimpleNamespace(s49=True,bf16=False,confidence_mode="fixed",kick_pi=1.5,kick_v=kv,critic_audit=audit)
            stats=s36.backward(net,z,d,torch.ones(3)/3,2,3,3,a,False,torch.tensor(1.),lambda *args:t)
            return stats,logits.grad,pi.grad
        ctrl,g,p=compute(.5)
        zero,h,q=compute(0.)
        no_stats,old,_=compute(.5,False)
        torch.testing.assert_close(ctrl[0]-zero[0],.25*ctrl[7])
        torch.testing.assert_close(p,q)
        torch.testing.assert_close(g,old)
        torch.testing.assert_close(ctrl[:len(no_stats)],no_stats)
        self.assertGreater(float(h.norm()),0.)
        self.assertGreater(float((g-h).norm()),0.)
        stats=s36.summarize([ctrl.tolist()+[1.,.5]])["critic_audit"]
        self.assertEqual(stats["act1_known"],0.)
        self.assertEqual(stats["act3_positive"],1.)
        self.assertAlmostEqual(stats["act1_dot"],float(((g-h)[0]*h[0]).sum()*9),places=6)
        self.assertAlmostEqual(sum(stats[f"act{a}_kd_sq"] for a in (1,2,3)),float(((g-h)*3).square().sum()),places=6)

    def test_paired(self):
        a=[dict(seed=i,won=int(i<9),floor=51) for i in range(10)]
        b=[dict(seed=i,won=int(i==9),floor=49) for i in range(10)]
        d=ev.paired_diff(a,b)
        self.assertEqual((d["left_only"],d["right_only"],d["win_pp"]),(9,1,80))
        self.assertAlmostEqual(d["p_exact"],22/1024)
        with self.assertRaises(ValueError):
            ev.paired_diff(a,b[::-1])
        with self.assertRaises(ValueError):
            ev.validate(a,0,128,True)

    def test_offline_controller_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(lab,"ROOT",Path(tmp)), \
                patch.object(lab,"OUT",Path(tmp)/"out"),patch.object(lab,"report"), \
                patch.object(lab.shutil,"disk_usage",return_value=SimpleNamespace(free=10**11)):
            lab.OUT.mkdir()
            arms=("ctrl","v0")
            pos={k:lab.START for k in arms}
            for arm in arms:
                d=lab.runpath(arm)
                d.mkdir(parents=True)
                (d/"latest.pt").write_bytes(b"mock")
            calls=[]
            def child(args,**kwargs):
                action,label,mark=args[-3:]
                if action=="train":
                    pos[label]=int(mark)
                if action=="dev":
                    (lab.OUT/f"dev-{label}-{mark}.json").write_text('{"rows":[]}',encoding="utf8")
                calls.append((action,label,int(mark)))
            with patch.object(lab,"check_run",side_effect=lambda arm:pos[arm]), \
                    patch.object(lab,"dev_drop",return_value=False), \
                    patch.object(lab,"verify",side_effect=lambda arm,d:int(d.parent.name)), \
                    patch.object(lab.subprocess,"run",side_effect=child):
                lab.run(Path(tmp),arms,1)
                self.assertEqual(calls,list(lab.tasks(arms)))
                calls.clear()
                lab.run(Path(tmp),arms,1)
                self.assertTrue(all(x[0]!="train" for x in calls))
                (lab.OUT/"DRAIN").touch()
                calls.clear()
                lab.run(Path(tmp),arms,1)
                self.assertFalse(calls)

    def test_cached_gpu_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            rows=[dict(seed=i,won=1,act=3,boss=1,floor=51,truncated=0,elite2=0) for i in range(128)]
            def cached(label,sha):
                return ev.evaluate(out,"validation",label,None,100,(0,128),sha)
            for label in ("ctrl","v0","T"):
                ev.save(out/f"validation-{label}-100.json",dict(rows=rows,
                        meta=dict(label=label,step=100,panel="validation",first=0,n=128,sha256="test")))
                cached(label,"test")
                with self.assertRaises(ValueError):
                    cached(label,"different")
            result=ev.summarize(out,("ctrl","v0"))
            self.assertEqual(result["contrasts"]["validation-0-v0_minus_ctrl"]["p_exact"],1.)
            self.assertEqual(result["scores"]["validation-v0-100"]["wins"],128)

    def test_dev_stop(self):
        rows=[dict(seed=62000000+i,won=0) for i in range(512)]
        self.assertTrue(lab.dev_drop(rows))
        self.assertFalse(lab.dev_drop([dict(r,won=1) for r in rows]))
