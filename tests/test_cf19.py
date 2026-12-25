"""No optimizer steps, GPU, live ledger or model evaluation. Synthetic outcomes only."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock
import json
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

import cf19 as c
import cf19_collect as gen
import cf19_stats as stats
from spire1 import cf_pairs as p
from test_lag19 import rows as lag_rows


def data(n=8):
    b = np.zeros(n,dtype=p.DT)
    b["obs"][:,[0,1,4,5,6,7,8,905,993,1253,1259]] = [50,80,2,10,9,1,4,1,1,1,2]
    b["obs"][:,3] = np.arange(n)%16+18
    b["obs"][:,2] = np.arange(n)
    b["seed"] = [s for s,k in p.splits().items() if k=="train"][:n]
    b["mask"][:,[0,5,80]] = 1
    b["weight"],b["lose"],b["steps"] = 1,5,1
    return b


def logs(a,n=64):
    rows = lag_rows("p2",n)
    for i,r in enumerate(rows,1):
        pair = a=="pair"
        events = [dict(batch=j,strong=3,loss=.5,margin=.3) for j in range(2,11,2)] if pair else []
        if pair and (i in (1,2,5) or i%8==0):
            events[0]["probe"] = dict(ratio=.1,last=.03,head=.01,main=5.,head_step=.0001)
        r["cf19"] = dict(events=events,round=i,alpha=.005*min(1,i/32) if pair else 0.,
                         cursor=i*40 if pair else 0,arm=a,bank="abc")
    return rows


def hold():
    return {a:dict(strong=dict(pairs=70,acc=.7,loss=.4)) for a in c.ARMS}


def initial(arm):
    return dict(step=c.UPDATE,cf19=dict(round=0,cursor=0,settings=p.binding(arm)))


class CFTests(unittest.TestCase):
    def test_gradient_direction_scale(self):
        z = torch.tensor([[1.,2.]],requires_grad=True)
        def loss(x,w=1.):
            return p.objective(x,torch.tensor([0]),torch.tensor([1]),torch.tensor([w]))[0]
        q = loss(z)
        self.assertGreater(q.item(),loss(z.flip(1)).item())
        torch.testing.assert_close(loss(z,.25),q/4)
        g = torch.autograd.grad(q,z)[0]
        self.assertLess(g[0,0],0)
        torch.testing.assert_close(g[0,0],-g[0,1])

    def test_actual_19m_vjp_and_flat_storage(self):
        from spire1.model import Spire1
        from spire1.amd_fusion import enable
        from spire1.precision import enable_bf16_residual
        from spire1.parallel import Worker
        torch.set_num_threads(2)
        net = Spire1("19m-ref")
        # On a prepared machine check the actual student parameters, no gameplay.
        path = c.folder("pair")/"latest.pt"
        if path.exists():
            ck = torch.load(path,map_location="cpu",weights_only=True)
            net.load_state_dict(ck["model"])
            del ck
        enable_bf16_residual(net)
        enable(net)
        w = SimpleNamespace(net=net,device="cpu")
        w.weights = torch.nn.utils.parameters_to_vector(net.parameters()).detach()
        w.grad = torch.full_like(w.weights,.0001)
        pos = 0
        with torch.no_grad():
            for param in net.parameters():
                param.set_(w.weights[pos:pos+param.numel()].view_as(param))
                param.grad = w.grad[pos:pos+param.numel()].view_as(param)
                pos += param.numel()
        Worker.check_storage(w)
        version = [t._version for t in net.parameters()]
        rank = p.Rank("base",initial("base"),"abc")
        rank.begin()
        self.assertIsNone(rank.add(w,2))
        self.assertTrue(torch.all(w.grad==.0001))
        b = data()
        with patch.object(p,"open_bank",return_value=b):
            rank = p.Rank("pair",initial("pair"),"abc")
            rank.begin()
            self.assertIsNone(rank.add(w,1))
            _,probe = rank.add(w,2)
            self.assertGreater(probe["head"],0)
            self.assertGreater(probe["last"],0)
            # Compare with the same per-parameter reduction as the VJP diagnostic.
            measured = torch.stack([(t.grad-.0001).norm() for t in net.parameters()]).norm()
            torch.testing.assert_close(measured,torch.tensor(probe["extra"]),rtol=.0001,atol=1e-7)
            Worker.check_storage(w)
            self.assertEqual(version,[t._version for t in net.parameters()])
            ck = dict(step=c.UPDATE+1,cf19=rank.state())
            restored = p.Rank("pair",ck,"abc")
            self.assertEqual(restored.cursor,8)
            self.assertTrue(np.array_equal(restored.order[8:],rank.order[8:]))
            with self.assertRaises(ValueError):
                p.Rank("pair",ck,"changed")
            with self.assertRaises(ValueError):
                p.Rank("base",ck,"abc")

    def test_split_mask_duplicate_cap(self):
        b = data()
        self.assertEqual(p.validate(b,"train")["strong"],8)
        for field,value in (("steps",129),("lose",6),("win",5),("weight",.5),("tick",4096)):
            bad = b.copy()
            bad[field][0] = value
            with self.assertRaises(ValueError):
                p.validate(bad,"train")
        with self.assertRaises(ValueError):
            p.validate(b,"hold")
        with self.assertRaises(ValueError):
            p.validate(np.concatenate([b,b]),"train")
        self.assertEqual(len(gen.partition(np.concatenate([b,b]))["train"]),8)
        self.assertTrue(np.all(np.bincount(p.stream(2049))==8))
        self.assertEqual(len(set(p.splits())),4096)
        self.assertEqual(c.seeds()["hold"]["n"],820)
        self.assertEqual(c.seeds()["validation"]["sha256"],
                         "ca112e1900ea6b700b39d27636f85b202bbf98b893df280463dd43ea7e204803")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"bank.npy"
            np.save(path,b,allow_pickle=False)
            self.assertEqual(p.validate(np.load(path,mmap_mode="r"),"train")["n"],8)

    def test_anchor_choice(self):
        x = data(1)[0]["obs"]
        z,t = np.full((2,146),-np.inf)
        z[[0,5,80]],t[[0,5,80]] = [3,2,1],[1,2,3]
        self.assertEqual(gen.pick(x,z,t)[:3],(0,80,True))
        x[1259] = x[1253]
        self.assertEqual(gen.pick(x,z,z)[:3],(0,80,False))
        z[80] = -np.inf
        self.assertIsNone(gen.pick(x,z,z))
        x[905] = 2
        self.assertIsNone(gen.pick(x,z,t))
        choices = [dict(tick=i,floor=i//10,teacher=False,critical=True,gap=1) for i in range(100)]
        chosen = gen.anchors(choices,42)
        self.assertEqual(len(chosen),16)
        self.assertLessEqual(max(Counter(v["floor"] for v in chosen.values()).values()),3)
        self.assertEqual(sum(v["uniform"] for v in chosen.values()),3)

    def test_native_clone_same_suffix(self):
        e = gen.fresh(17)
        f = e.clone()
        for _ in range(40):
            if e.done:
                break
            moves = np.flatnonzero(e.mask())
            a = int(moves[0])
            self.assertIsNone(gen.fork(e,a,a))
            if len(moves)>1:
                gen.fork(e,a,int(moves[1]))
            gen.step(e,a)
            gen.step(f,a)
            self.assertEqual(gen.public(e),gen.public(f))
        self.assertEqual((e.done,e.won,e.floor),(f.done,f.won,f.floor))

    def test_strong_weak_cut(self):
        x = data(1)[0]["obs"]
        y = x.copy()
        y[0] -= 8
        dead,live = ("death",y),("pass",x)
        self.assertEqual(gen.preference(live,dead),(True,1.))
        self.assertEqual(gen.preference(dead,live),(False,1.))
        self.assertEqual(gen.preference(live,("pass",y)),(True,.25))
        y[17] += 1
        self.assertIsNone(gen.preference(live,("pass",y)))
        self.assertIsNone(gen.preference(live,("cut",y)))
        e = SimpleNamespace(done=False,observe=lambda:x)
        self.assertEqual(gen.outcome(e,128,0)[0],"cut")
        self.assertEqual(gen.outcome(e,10,4086)[0],"cut")

    def test_simulated_pair_pipeline(self):
        b = data(1)[0]
        x = b["obs"].copy()
        x[6:8] = [2,0]
        good = SimpleNamespace(done=False,observe=lambda:x)
        y = x.copy()
        y[0] = 0
        bad = SimpleNamespace(done=True,won=False,lost=True,observe=lambda:y)
        cand = dict(tick=0,a=0,b=5,teacher=True,uniform=False)
        items = [(int(b["seed"]),cand,b["obs"],b["mask"],(bad,good))]
        result = np.array(list(gen.simulate(iter(items),None,Counter(),lambda:None)),dtype=p.DT)
        self.assertEqual(p.validate(result,"train")["strong"],1)
        self.assertEqual(result[0]["win"],5)

    def test_gate_and_time(self):
        groups = {a:logs(a) for a in c.ARMS}
        g = stats.gate(groups,hold(),"abc")
        self.assertTrue(g["passed"])
        plan = stats.allocate(g,40000)
        self.assertEqual(plan["target"],386)
        self.assertEqual(stats.allocate(g,plan["required_s"]["386"]-1)["target"],322)
        self.assertIsNone(stats.allocate(g,plan["required_s"]["322"]-1)["target"])
        lower = hold()
        lower["pair"]["strong"].update(acc=.63,loss=.6)
        self.assertFalse(stats.gate(groups,lower,"abc")["passed"])
        for i in (8,16,24):
            groups["pair"][i-1]["cf19"]["events"][0]["probe"]["ratio"] = .31
        self.assertFalse(stats.gate(groups,hold(),"abc")["passed"])
        groups["pair"][3]["cf19"]["cursor"] -= 8
        with self.assertRaises(ValueError):
            stats.gate(groups,hold(),"abc")

    def test_cli_guards(self):
        from spire1 import train as engine, devices, amd_windows
        self.assertEqual([j for j,(x,y) in enumerate(zip(*(c.recipe(a,2) for a in c.ARMS))) if x!=y],[2])
        for a in c.ARMS:
            with tempfile.TemporaryDirectory() as tmp,ExitStack() as st:
                st.callback(os.chdir,Path.cwd())
                st.enter_context(patch.object(c.lab.base,"ROOT",Path(tmp)))
                st.enter_context(patch.object(c.lab.base,"assets"))
                st.enter_context(patch.object(p,"sha",return_value="abc"))
                train = st.enter_context(patch.object(c.amd19,"train"))
                st.enter_context(patch.object(sys,"argv",["amd19.py",*c.recipe(a,2)]))
                st.enter_context(patch.dict(os.environ,SPIRE_LAB_DEADLINE="123",SPIRE_CF_BANK="abc",
                                             SPIRE_CF_JOB=f"vlab_cf_{a}/{c.absolute(2)}"))
                c.amd19.main()
                args = train.call_args.args[0]
                args.updates = 2
                cli = c.amd19.amd_recipe(args,"latest.pt")
                st.enter_context(patch.object(sys,"argv",["spire1.train",*cli]))
                st.enter_context(patch.object(torch.version,"hip","stub",create=True))
                st.enter_context(patch.object(devices,"ALLOWED",(0,)))
                st.enter_context(patch.object(amd_windows,"verify",side_effect=StopIteration))
                with self.assertRaises(StopIteration):
                    engine.main(amd_solo=True)
                os.environ["SPIRE_CF_BANK"] = "wrong"
                with self.assertRaises(ValueError):
                    engine.main(amd_solo=True)

    def test_complete_dispatch_pause_resume_and_low_yield(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as st:
            out = Path(tmp)
            bank = out/"bank.json"
            bank.write_bytes(b"abc")
            runner = st.enter_context(patch.object(c.subprocess,"run"))
            clock = st.enter_context(patch.object(c.time,"time",return_value=10.))
            st.enter_context(patch("builtins.print"))
            good = dict(passed=True,counts={})
            for k,v in dict(OUT=out,LEDGER=out/"budget.json",BANK=bank,
                            folder=lambda a:out/a,history=lambda a:logs(a,2 if runner.call_count<=3 else 64),
                            bank_info=lambda:good,held=lambda s,a,n:hold()[a],
                            panel_path=lambda *t:bank,snapshot=lambda *t:bank,panel=lambda *t:[],
                            dev_drop=lambda r:False).items():
                st.enter_context(patch.object(c,k,v))
            st.enter_context(patch.object(c.lab,"sha",return_value="abc"))
            state = dict(schema="cf-v1",seeds=c.seeds(),origin=c.ASSETS["resume"]["sha256"],
                         start=10,end=10+c.WINDOW,old=tmp,done={},seconds={})
            (out/"DRAIN").touch()
            self.assertEqual(c.execute(state,True),"paused")
            self.assertFalse(c.recover(state,c.COLLECT,"token"))
            (out/"DRAIN").unlink()
            good["passed"] = False
            self.assertEqual(c.execute(state,True),"bank_failed")
            self.assertFalse(state["done"])
            good["passed"] = True
            runner.reset_mock()
            self.assertEqual(c.execute(state,True),"complete")
            self.assertEqual(len(c.read()["done"]),21)
            self.assertEqual(c.execute(state,True),"complete")
            self.assertEqual(runner.call_count,21)
            clock.return_value = state["end"]
            self.assertEqual(c.execute(state,True),"deadline")
            self.assertFalse(c.enough(dict(commit_free_mib=13311,ram_free_mib=8000),
                                      dict(free_mib=11000,edge_c=70,hotspot_c=85)))

    def test_adoption_and_missing_panel(self):
        groups = {a:[dict(seed=91720000+i,won=int(i<40),floor=25,truncated=0) for i in range(2048)]
                  for a in (*c.ARMS,"start","T")}
        for r in groups["pair"][40:80]:
            r["won"] = 1
        d = dict(contrasts={})
        stats.compare(d,groups)
        self.assertTrue(d["primary"]["adopt"])
        for r in groups["pair"][-11:]:
            r["truncated"] = 1
        stats.compare(d,groups)
        self.assertFalse(d["primary"]["adopt"])
        groups["T"].pop()
        with self.assertRaises(ValueError):
            stats.compare({},groups)

    def test_cut_batch_does_not_consume_future_pairs(self):
        from spire1.async_pair import AsyncPair
        from spire1 import s36
        # Execute the real minibatch loop on synthetic CPU buffers. Mock out the
        # optimizer, rollout and backward kernels. A KL stop on batch 3 skips 4.
        obj = AsyncPair.__new__(AsyncPair)
        obj.pace = obj.helper = None
        obj.current = (None,0.)
        obj.single = obj.solo_overlap = False
        obj.wide_learner = True
        obj.source = None
        obj.args = SimpleNamespace(epochs=1,batch=2,publish_after=2,kl_feedback=True)
        obj.publish_pending = Mock()
        publish = obj.publish_pending
        obj.cf_rank = Mock()
        obj.cf_rank.add.return_value = None
        d = dict(obs=torch.zeros(8,8),legal=torch.ones(8,2),adv=torch.arange(8).float(),
                 known=torch.ones(8),resolved=torch.ones(8))
        obj.worker = SimpleNamespace(device="cpu",data=d,grad=None,weights=None,check_storage=Mock())
        obj.minibatch = Mock(side_effect=[([0.]*5+[kl,0.,0.],2,0,0) for kl in (.001,.001,.04)])
        opt = SimpleNamespace(param_groups=[{}])
        with patch("spire1.async_pair.flat_step",return_value=([0.]*10,1.)) as step, patch.object(
                s36,"summarize",return_value={}):
            result = obj.learn(None,opt,{})
        self.assertEqual(step.call_count,3)
        self.assertEqual(result["minibatches"],3)
        publish.assert_called_once()
        self.assertEqual([a.args[1] for a in obj.cf_rank.add.call_args_list],[1,2,3])

    def test_bank_minimum_and_digest(self):
        counts = dict(train=dict(n=2048,strong=256,seeds=256,top_wins=1010),
                      hold=dict(n=512,strong=64,seeds=64,top_wins=256))
        self.assertTrue(p.feasible(counts))
        for part in counts.values():
            for key in ("n","strong","seeds"):
                part[key] -= 1
                self.assertFalse(p.feasible(counts))
                part[key] += 1
        counts["hold"]["top_wins"] = 0
        self.assertFalse(p.feasible(counts))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c.SAVE(root/"bank.json",dict(passed=True,hashes=dict(train="stale")))
            np.save(root/"train.npy",data())
            with self.assertRaises(ValueError):
                p.open_bank("train",p.sha(root/"bank.json"),root)

    def test_collect_and_replay_with_scripted_actions(self):
        # Deterministic toy observations. The alternative finishes the fight,
        # and the student loses on the following step in the original branch.
        import copy
        class Game:
            def __init__(self,s):
                self.s,self.n,self.done,self.won,self.lost,self.floor = s,0,False,False,False,24
            def observe(self):
                x = data(1)["obs"][0].copy()
                x[2] = self.s%1000+self.n
                if self.won:
                    x[6:8] = (2,0)
                if self.lost:
                    x[0] = 0
                return x
            def mask(self):
                m = np.zeros(146,dtype=np.uint8)
                m[0] = 1
                m[5] = int(self.n==0)
                return m
            def clone(self):
                return copy.deepcopy(self)
            def step(self,a):
                self.n += 1
                self.won = a==5
                self.lost = self.n==2
                self.done = self.won or self.lost
                return True
        def scripted(net,obs,m):
            z = np.full((len(obs),146),-np.inf)
            z[:,0] = 1
            z[:,5] = np.where(np.asarray(m)[:,5],net,-np.inf)
            return z
        count = Counter()
        with patch.object(gen,"fresh",Game),patch.object(gen,"infer",scripted):
            groups = gen.parents([p.FIRST],0.,2.,count,lambda:None)
            items = gen.forks(groups,count,lambda:None)
            b = np.array(list(gen.simulate(items,0.,count,lambda:None)),dtype=p.DT)
        self.assertEqual(len(b),1)
        self.assertEqual(b["win"][0],5)
        self.assertEqual(count["branch_steps"],3)
        self.assertEqual(p.validate(b,p.splits()[p.FIRST])["strong"],1)

    def test_memory_recovery_token(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as st:
            root = Path(tmp)
            for k,v in dict(OUT=root,LEDGER=root/"budget.json",folder=lambda a:root/a,
                            revision=lambda:"clean",lock_paths=lambda old:[root/"test.lock"]).items():
                st.enter_context(patch.object(c,k,v))
            gpu = Mock()
            gpu.read.return_value = dict(free_mib=9900,edge_c=75,hotspot_c=91)
            st.enter_context(patch.object(c.amd19,"ADL",return_value=gpu))
            st.enter_context(patch.object(c.amd19,"ram",return_value=dict(commit_free_mib=13312,ram_free_mib=4608)))
            st.enter_context(patch.object(c.shutil,"disk_usage",return_value=SimpleNamespace(free=12*2**30)))
            st.enter_context(patch.object(c.time,"sleep"))
            st.enter_context(patch.object(c.time,"monotonic",side_effect=range(0,65,5)))
            task = ("hold","base",64)
            state = dict(end=1e12,old=tmp,commit="clean",recoveries=[])
            c.amd19.memory_pause(root,"token")
            self.assertFalse(c.recover(state,task,"wrong"))
            self.assertTrue(c.recover(state,task,"token"))
            self.assertEqual(len(state["recoveries"]),1)
            c.amd19.memory_pause(root,"token")
            state["recoveries"] = [{}]*4
            self.assertFalse(c.recover(state,task,"token"))
            self.assertTrue((root/"DRAIN").exists())

    def test_disk_manifest_to_sampler(self):
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as st:
            root = Path(tmp)
            blocks = root/"blocks"
            blocks.mkdir()
            st.enter_context(patch.object(gen,"OUT",root))
            st.enter_context(patch.object(c,"OUT",root))
            st.enter_context(patch.object(c,"BANK",root/"bank.json"))
            st.enter_context(patch("builtins.print"))
            # Two synthetic preferences per source, both label directions.
            for offset in range(0,p.COUNT,128):
                first = p.FIRST+offset
                rows = data(256)
                rows["seed"] = np.repeat(np.arange(first,first+128),2)
                rows["obs"][:,2] += offset*2
                rows["top"][::2] = 1
                path = blocks/f"{first}.npy"
                np.save(path,rows)
                c.SAVE(path.with_suffix(".json"),dict(first=first,sha256=p.sha(path),
                       source=c.ASSETS["start"]["sha256"],teacher=c.ASSETS["T"]["sha256"]))
            gen.finalize(blocks)
            self.assertTrue(c.bank_info()["passed"])
            for part,n in [("train",6552),("hold",1640)]:
                rows = p.open_bank(part,p.sha(c.BANK),root)
                self.assertEqual(len(rows),n)
                self.assertIsInstance(rows,np.memmap)
                del rows
            # An incomplete parent block is never merged.
            (blocks/"interrupted.json").write_text("{}")
            gen.finalize(blocks)
            self.assertEqual(c.bank_info()["source_seeds"],4096)
