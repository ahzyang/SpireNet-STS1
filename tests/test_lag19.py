"""CPU-only protocol checks. No game, GPU, optimizer or real run directories."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock
from types import SimpleNamespace

import torch

import amd19
import lag19 as c
import lag19_stats as s
from spire1 import s36


def rows(a,n=64):
    p = s.PUB[a]
    result = []
    for i in range(n):
        restart = i in (0,2,64,193)
        age = 0 if restart else 10-p
        pre = s.OPT+10*i
        result.append(dict(update=s.UPDATE+i+1,steps=c.absolute(i+1),pre_step=pre,ema_steps=pre+10,
            lag_steps=age,actor_restart=restart,next_publish_at=None if i+1 in (2,64,193,n) else p,
            publish_fallback=False,publish_after=p,acting_weights="online",physical_cards=[0],
            mix={"10":1.},kick_pi=1.5,kick_v=.5,kick_factor=1.,base_lr=.0000225,kl_feedback=True,
            trained_rows=s.ROWS,mb_kl=[.002]*10,mb_lr=[.00002]*10,mb_grad_norm=[.6]*10,
            mb_choices=[600]*10,mb_clipped=[33]*10,kl_stop=False,first_kl=.004 if p==2 else .002,
            lag_audit={"a1_other_clear_choices":6000},wait_s=1.,learn_s=17.,
            active_s=(i+1)*(22 if p==2 else 26),published_step=pre-age))
    return result


class LagTests(unittest.TestCase):
    def test_analytic_vs_autograd(self):
        torch.manual_seed(93)
        x = torch.zeros(8,10)
        x[:,4] = torch.tensor([1,1,1,2,2,3,3,3])
        x[:,6] = torch.tensor([1,9,2,9,8,7,9,5])
        x[:,7] = x[:,6]==9
        legal = torch.ones(8,4,dtype=torch.bool)
        legal[:,3] = False
        legal[-1,1:] = False
        z = torch.randn(8,4).masked_fill(~legal,-torch.inf).requires_grad_()
        t = torch.randn_like(z)
        adv = torch.tensor([1.,-1.,1.,-1.,1.,-1.,1.,1.])
        d = dict(obs=x,action=torch.zeros(8,dtype=torch.long),adv=adv,legal=legal)
        p = s36.rollout_dist(z,legal,x,True)
        ratio = p[:,0]/p[:,0].detach()*torch.tensor([1.4,.5,.6,1.3,.95,1.,1.1,1.5])
        mask = (legal.sum(1)>1).float()
        pg = torch.autograd.grad(-(torch.minimum(ratio*adv,ratio.clamp(.8,1.2)*adv)*mask).sum(),z)[0]
        pi,_ = s36.kick_terms(dict(logits=z,value=adv),dict(logits=t,value=adv),x,legal,mask,8)
        kd = torch.autograd.grad(1.5*pi,z)[0]
        vals = s36.lag_stats(z,t,d,p,ratio)
        self.assertFalse(vals.requires_grad)
        totals = dict(zip(s36.LAG_KEYS,vals.view(-1,7).sum(0)))
        for k,want in dict(choices=7.,clipped=2.,ppo_sq=pg.square().sum(),kd_sq=kd.square().sum(),
                           dot=(pg*kd).sum()).items():
            torch.testing.assert_close(totals[k],torch.as_tensor(want),atol=1e-6,rtol=1e-5)

    def test_identical_backward_and_shapes(self):
        def run(audit,kick):
            pi = torch.tensor([[1.,2.],[.1,.4]],requires_grad=True)
            centers = torch.arange(2.)
            net = SimpleNamespace(centers=centers,value_dist=lambda y:torch.eye(2))
            v = pi.softmax(1)@centers
            z = dict(logits=pi,value=v,value_logits=pi,pwin_logit=v,hp_pred=v,floors_pred=v)
            x = torch.zeros(2,10)
            x[:,4] = 1
            d = dict(obs=x,adv=centers,legal=torch.ones_like(pi,dtype=torch.bool),
                     action=torch.zeros(2,dtype=torch.long),logp=-centers,ret=centers,
                     win_y=centers,hp_y=centers,floor_y=centers,known=centers,resolved=centers)
            args = SimpleNamespace(critic_audit=True,confidence_mode="fixed",kick_pi=1.5,kick_v=.5,
                                   lag_audit=audit,bf16=False,s49=True)
            teacher = lambda *_:dict(value=centers,logits=torch.zeros_like(pi))
            raw = s36.backward(net,z,d,torch.ones(2)/2,1,1,2,args,False,kick,teacher)
            return raw,pi.grad
        old,grad = run(False,1.)
        new,newgrad = run(True,torch.tensor(1.))
        self.assertTrue(torch.equal(old,new[:len(old)]) and torch.equal(grad,newgrad))
        empty,_ = run(True,0.)
        self.assertEqual(empty.shape,new.shape)
        self.assertEqual(len(new),8+len(s36.CONFIDENCE_FIELDS)+len(s36.CRITIC_FIELDS)+len(s36.LAG_FIELDS))
        data = s36.summarize([new.tolist()+[.7,.6]]*2)
        self.assertEqual(data["lag_audit"]["a1_other_close_choices"],4.)
        self.assertEqual(data["critic_audit"]["act1_rows"],4.)
        self.assertEqual(data["grad_norm"],.7)

    def test_only_publish_differs(self):
        self.assertEqual([i for i,(x,y) in enumerate(zip(c.recipe("p2",2),c.recipe("p6",2))) if x!=y],
                         [2,len(c.recipe("p2",2))-1])
        for a in c.ARMS:
            with tempfile.TemporaryDirectory() as tmp, patch.object(c.lab.base,"ROOT",Path(tmp)), \
                    patch.object(c.lab.base,"assets"),patch.object(amd19,"train") as train, \
                    patch.object(sys,"argv",["amd19.py",*c.recipe(a,2)]), \
                    patch.dict(os.environ,SPIRE_LAB_DEADLINE="123"):
                cwd = Path.cwd()
                try:
                    amd19.main()
                    args = train.call_args.args[0]
                    args.updates = 2
                    cli = amd19.amd_recipe(args,"latest.pt")
                    self.assertEqual(cli[cli.index("--publish-after")+1],a[-1])
                    self.assertIn("--kl-feedback",cli)
                    self.assertEqual(cli[cli.index("--learner-mib")+1],"8192")
                    from spire1 import train as engine, devices, amd_windows
                    # Parse and validate the actual training arguments, stopping before hardware.
                    with patch.object(sys,"argv",["spire1.train",*cli]), \
                            patch.object(torch.version,"hip","stub",create=True), \
                            patch.object(devices,"ALLOWED",(0,)), \
                            patch.object(amd_windows,"verify",side_effect=StopIteration):
                        with self.assertRaises(StopIteration):
                            engine.main(amd_solo=True)
                finally:
                    os.chdir(cwd)

    def test_gate_and_clock(self):
        logs = {a:rows(a) for a in c.ARMS}
        g = s.gate(logs)
        self.assertTrue(g["passed"])
        plan = s.allocate(g,40000)
        self.assertEqual(plan["target"],450)
        self.assertEqual(s.allocate(g,plan["required_s"]["450"]-1)["target"],386)
        self.assertIsNone(s.allocate(g,20000)["target"])
        for r in logs["p6"]:
            r["first_kl"] = .0031
        self.assertFalse(s.gate(logs)["passed"])
        logs["p2"][55]["published_step"] += 1
        with self.assertRaises(ValueError):
            s.gate(logs)

    def test_dev(self):
        old = json.loads((s.ARCH/f"dev-ctrl-{s.START}.json").read_bytes())["rows"]
        self.assertFalse(s.dev_drop(old))
        self.assertTrue(s.dev_drop([dict(r,won=0) for r in old]))
        with self.assertRaises(ValueError):
            s.dev_drop(old[:-1])

    def test_early_kl_one_fallback(self):
        from spire1.train import finish_publication
        pending = Mock()
        fake = SimpleNamespace(publish_pending=pending)
        finish_publication(fake)
        finish_publication(fake)
        pending.assert_called_once_with()
        log = rows("p6",2)
        log[0].update(next_publish_at=3,publish_fallback=True,ema_steps=s.OPT+3,
                      trained_rows=3*8192,kl_stop=True,first_kl=.01)
        for k in ("mb_kl","mb_lr","mb_choices","mb_grad_norm","mb_clipped"):
            log[0][k] = log[0][k][:3]
        log[0]["mb_kl"][-1] = .04
        log[0]["lag_audit"]["a1_other_clear_choices"] = 1800
        log[1].update(pre_step=s.OPT+3,ema_steps=s.OPT+13,lag_steps=0,published_step=s.OPT+3)
        self.assertEqual(s.verify_rows("p6",log),s.OPT+13)

    def test_memory_does_not_clear_manual_or_kl(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(c,"OUT",Path(tmp)), \
                patch.object(c,"folder",side_effect=lambda a:Path(tmp)/a),patch.object(amd19,"ADL") as gpu:
            run = Path(tmp)/"p6"
            run.mkdir()
            amd19.memory_pause(run,"token")
            flag = Path(tmp)/"DRAIN"
            flag.touch()
            self.assertFalse(c.recover({},("train","p6",64),"token"))
            flag.unlink()
            (run/"train.jsonl").write_text('{"audit_pause":"KL"}\n')
            self.assertFalse(c.recover({},("train","p6",64),"token"))
            self.assertTrue((run/"DRAIN").exists())
            gpu.assert_not_called()

    def test_ledger_and_simulated_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            out = Path(tmp)
            for name,item in dict(OUT=out,LEDGER=out/"budget.json",paused=lambda:[],
                                  history=lambda a:rows(a,2 if runner.call_count<=2 else 64),
                                  snapshot=lambda a,n:out/"budget.json",
                                  panel_path=lambda *t:out/"budget.json",panel=lambda *t:[],
                                  dev_drop=lambda r:False).items():
                stack.enter_context(patch.object(c,name,item))
            clock = stack.enter_context(patch.object(c.time,"time",return_value=1000.))
            runner = stack.enter_context(patch.object(c.subprocess,"run"))
            stack.enter_context(patch("builtins.print"))
            ledger = dict(schema="lag-v1",seeds=s.seeds(),origin=s.ASSETS["resume"]["sha256"],
                          start=1000,end=1000+c.WINDOW,old=tmp,done={},seconds={})
            self.assertEqual(c.execute(ledger,False),"complete")
            self.assertEqual(len(ledger["done"]),16)
            self.assertEqual(runner.call_count,16)
            self.assertEqual(c.read()["plan"]["target"],450)
            self.assertEqual(c.execute(ledger,False),"complete")
            self.assertEqual(runner.call_count,16)
            clock.return_value = ledger["end"]
            self.assertEqual(c.execute(ledger,False),"deadline")
            ledger["end"] += 1
            c.SAVE(c.LEDGER,ledger)
            with self.assertRaises(ValueError):
                c.read()

    def test_memory_token_and_stable_window(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            out = Path(tmp)
            f = out/"DRAIN"
            for name,item in dict(OUT=out,LEDGER=out/"budget.json",folder=lambda a:out/a).items():
                stack.enter_context(patch.object(c,name,item))
            gpu = Mock()
            gpu.read.return_value = dict(free_mib=10000,edge_c=75,hotspot_c=89)
            stack.enter_context(patch.object(amd19,"ADL",return_value=gpu))
            stack.enter_context(patch.object(amd19,"ram",return_value=dict(commit_free_mib=13312,ram_free_mib=4608)))
            stack.enter_context(patch.object(c.shutil,"disk_usage",return_value=SimpleNamespace(free=12*2**30)))
            stack.enter_context(patch.object(c.time,"sleep"))
            stack.enter_context(patch.object(c.time,"monotonic",side_effect=range(0,65,5)))
            stack.enter_context(patch.object(c,"revision",return_value="test"))
            stack.enter_context(patch.object(c,"lock_paths",return_value=[out/"test.lock"]))
            state = dict(end=1e12,recoveries=[],old=tmp,commit="test")
            task = ("dev","p2",193)
            f.touch()
            amd19.memory_pause(out,"abc")
            self.assertFalse(c.recover(state,task,"abc"))
            f.unlink()
            amd19.memory_pause(out,"abc")
            self.assertFalse(c.recover(state,task,"xyz"))
            self.assertTrue(c.recover(state,task,"abc"))
            self.assertFalse(f.exists())
            self.assertEqual(gpu.read.call_count,13)
            self.assertFalse(c.enough(dict(commit_free_mib=13311,ram_free_mib=8000),gpu.read()))

    def test_paired_direction_and_cuts(self):
        groups = {a:[dict(seed=i,won=int(i<30),floor=30,truncated=0) for i in range(128)]
                  for a in (*s.ARMS,"start","T")}
        for r in groups["p6"][30:50]:
            r["won"] = 1
        d = c.ev.paired_diff(groups["p6"],groups["p2"])
        data = dict(contrasts={"validation-0-p6_minus_p2":d})
        s.compare(data,groups)
        self.assertTrue(data["primary"]["adopt"])
        self.assertEqual(data["transitions"]["p6"]["new"],20)
        groups["p6"][-1]["truncated"] = 1
        s.compare(data,groups)
        self.assertFalse(data["primary"]["adopt"])
