"""Virtual-clock suite. No devices, policy rollouts, or optimizer steps."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import triple19 as tri
import value19 as lab
import value19_eval as ev
from spire1.episode_aux import EpisodeReservoir, label_counts
from spire1.train import extension_elapsed


class TestTriple(unittest.TestCase):
    def setUp(self):
        stack=ExitStack()
        self.addCleanup(stack.close)
        root=Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.multiple(lab,ROOT=root,OUT=root,PREFIX="",MARKS=()))
        tri.configure()
        lab.OUT.mkdir(parents=True)
        self.clock=1000
        self.pos={a:tri.START for a in tri.ARMS}
        self.state=dict(start=1000,end=1000+43200-tri.CLOSE,schema=1,optional={},seconds={},
                        core_complete=False,done={},status="running")
        self.calls=[]
        self.rate=3659.
        self.slow_tail=False
        self.drain_at=None
        for a in tri.ARMS:
            d=lab.runpath(a)
            d.mkdir(parents=True)
            (d/"latest.pt").write_bytes(b"mock")
        def files(a,m):
            if a in tri.ARMS:
                return lab.snapshot(a,m),m
            src=root/a
            src.write_bytes(a.encode())
            return src,lab.META["F" if a in lab.OFF else a]["samples"]
        for obj,name,fn in [(lab,"check_run",lambda a:self.pos[a]),(tri.time,"time",lambda:self.clock),
                            (tri.subprocess,"run",self.fake),(lab,"dev_drop",lambda rows:False),
                            (lab,"report",lambda *a:None),(lab,"files",files),
                            (tri,"check_delayed",lambda m:None)]:
            stack.enter_context(patch.object(obj,name,fn))

    def fake(self,cmd,check):
        act,a,m,k=cmd[-4:]
        m,k=int(m),int(k)
        state=tri.read_budget()
        self.assertTrue(tri.allowed(state,act,a,m,k))
        self.calls.append((act,a,m,k))
        if act=="train":
            self.clock+=(m-self.pos[a])/self.rate+30
            self.pos[a]=m
            if self.slow_tail and m>tri.FLOOR and a=="v0":
                self.clock=state["plan"]["extension_end"]+5
                self.pos[a]-=tri.ROWS
        else:
            src,step=lab.files(a,m)
            first,n=lab.PANELS[act]
            path=lab.OUT/f"{act}-{a}-{step}.json"
            part=path.with_suffix(".partial")
            size=k or n
            old=len(json.loads(part.read_bytes())["rows"]) if part.exists() else 0
            self.clock+=(size-old)*.29+5
            rows=[dict(seed=i,won=int(i%5!=0),floor=49,boss=1,truncated=0,act=3,elite2=0)
                  for i in range(first,first+size)]
            meta=dict(sha256=lab.sha(src),label=a,step=step,n=n,first=first,panel=act)
            lab.save(part,dict(meta=meta,rows=rows))
            if not k:
                part.replace(path)
        if self.drain_at==len(self.calls):
            (lab.OUT/"DRAIN").touch()

    def simulate(self):
        self.state["status"]="running"
        tri.record(self.state)
        tri.run(lab.ROOT,self.state)
        self.state=tri.read_budget()
        return self.state

    def test_fast(self):
        s=self.simulate()
        self.assertTrue(s["core_complete"])
        self.assertEqual(s["final"],tri.GOAL)
        self.assertEqual(len([a for a in self.calls if a[0]=="train"]),12)
        self.assertTrue(all(s["optional"].values()))
        self.assertLess(self.clock,s["end"])
        self.assertEqual(tri.GOAL-tri.START,35020800)
        self.assertEqual(tri.FLOOR-tri.START,30040064)
        self.assertTrue(all(lab.runpath(a).name.startswith("vlab_tri_") for a in tri.ARMS))

    def test_floor_only(self):
        self.rate=2350.
        s=self.simulate()
        self.assertTrue(s["core_complete"])
        self.assertEqual(s["final"],tri.FLOOR)
        self.assertFalse(any(s["optional"].values()))
        self.assertLess(self.clock,s["end"])

    def test_spare_time_for_short_bundle(self):
        self.rate=2380.
        s=self.simulate()
        self.assertTrue(s["core_complete"])
        self.assertEqual(s["optional"],dict(sync=False,masks=True))
        self.assertLess(self.clock,s["end"])

    def test_intermediate(self):
        self.rate=2600.
        s=self.simulate()
        self.assertTrue(s["core_complete"])
        self.assertTrue(tri.FLOOR<s["final"]<tri.GOAL)
        self.assertEqual(set(self.pos.values()),{s["final"]})
        self.assertLess(self.clock,s["end"])

    def test_slowdown(self):
        self.slow_tail=True
        s=self.simulate()
        self.assertTrue(s["core_complete"])
        self.assertEqual(s["final"],tri.FLOOR)
        self.assertTrue(s["prefix_first"])
        self.assertEqual(self.pos["ctrl"],tri.GOAL)
        self.assertEqual(self.pos["delayed"],tri.FLOOR)
        self.assertEqual(sum(t[-1]==512 for t in self.calls),4)
        self.assertEqual({t[2] for t in self.calls if t[0]=="validation"},{tri.FLOOR})

    def test_slowest_arm_and_eval_reserve(self):
        t={f"train_{a}_{mark}":4000 for a in tri.ARMS for mark in (tri.MID,tri.FLOOR)}
        self.assertEqual(tri.plan(t,0,8500)["target"],tri.GOAL)
        t[f"train_delayed_{tri.FLOOR}"]=7000
        self.assertLess(tri.plan(t,0,8500)["target"],tri.GOAL)
        t[f"dev_ctrl_{tri.MID}"]=380
        self.assertEqual(tri.plan(t,0,8500)["target"],tri.FLOOR)

    def test_worker_scope_and_clock(self):
        state=dict(self.state,old=str(lab.ROOT),plan=dict(target=tri.GOAL,extension_end=5000))
        with patch.dict(os.environ),patch.object(lab,"worker") as worker:
            tri.child(lab.ROOT,state,"train","delayed",tri.GOAL,0)
            self.assertEqual(os.environ["SPIRE_EXTENSION_END"],"5000")
            self.assertEqual(float(os.environ["SPIRE_LAB_DEADLINE"]),state["end"])
            worker.assert_called_once()
            self.clock=5100
            tri.child(lab.ROOT,state,"train","v0",tri.GOAL,0)
            worker.assert_called_once()
            tri.child(lab.ROOT,state,"dev","ctrl",tri.MID,0)
            self.assertNotIn("SPIRE_EXTENSION_END",os.environ)
            self.assertEqual(worker.call_count,2)

    def test_regression_drains_before_next_arm(self):
        with patch.object(lab,"dev_drop",return_value=True):
            self.assertEqual(self.simulate()["status"],"paused")
        self.assertTrue(tri.drained())
        self.assertEqual(self.calls[-1][:3],("dev","ctrl",tri.MID))
        self.assertEqual(self.pos["v0"],tri.SMOKE)

    def test_resume(self):
        self.drain_at=8
        s=self.simulate()
        self.assertEqual(s["status"],"paused")
        self.assertEqual(len(self.calls),8)
        (lab.OUT/"DRAIN").unlink()
        old=s["end"]
        s=self.simulate()
        self.assertTrue(s["core_complete"])
        self.assertEqual(s["end"],old)
        self.assertEqual(len({(a,m) for act,a,m,_ in self.calls if act=="train"}),12)
        self.assertEqual(sum(act=="train" for act,*_ in self.calls),12)

    def test_expired(self):
        self.clock=self.state["end"]
        self.assertEqual(self.simulate()["status"],"deadline")
        self.assertFalse(self.calls)
        self.state["end"]+=3600
        tri.record(self.state)
        with self.assertRaises(ValueError):
            tri.read_budget()

    def test_extension_guard(self):
        with patch.dict(os.environ,SPIRE_EXTENSION_END="990"):
            self.assertTrue(extension_elapsed(SimpleNamespace(run="vlab_tri_ctrl",critic_audit=True)))
            self.assertFalse(extension_elapsed(SimpleNamespace(run="vlab_ctrl",critic_audit=True)))
        self.assertFalse(tri.allowed(self.state,"train","ctrl",tri.GOAL,0))
        self.assertFalse(tri.allowed(self.state,"validation","T",tri.FLOOR,0))

    def test_label_origin(self):
        q=EpisodeReservoir(1,42)
        obs=np.zeros((2,1,9),np.float32)
        obs[:,:,4]=1
        done=np.zeros((2,1),bool)
        cut=done.copy()
        floor=np.full((2,1),51)
        self.assertFalse(q.collect(obs,done,cut,done,floor))
        obs[:,:,4]=3
        done[1]=True
        rows=q.collect(obs,done,cut,done,floor)
        counts=label_counts(rows)
        self.assertEqual(counts["1"],dict(positive=1,used=1,cross_fragment=1))
        self.assertEqual(counts["3"]["cross_fragment"],0)

    def test_holm(self):
        for name,wins in zip((*tri.ARMS,"T"),(100,107,108,110)):
            rows=[dict(seed=i,won=int(i<wins),floor=49,boss=1,truncated=0,act=3,elite2=0)
                  for i in range(128)]
            m=dict(label=name,step=tri.FLOOR if name!="T" else 10,panel="validation",first=0,n=128)
            lab.save(lab.OUT/f"validation-{name}-0.json",dict(meta=m,rows=rows))
        d=ev.summarize(lab.OUT,tri.ARMS)["contrasts"]
        self.assertEqual(len(d),6)
        self.assertEqual(d["validation-0-delayed_minus_ctrl"]["p_holm"],2*2/256)
        self.assertEqual(d["validation-0-v0_minus_ctrl"]["p_holm"],2/128)
        self.assertNotIn("p_holm",d["validation-0-delayed_minus_v0"])
        m.update(label="ctrl",step=tri.GOAL)
        lab.save(lab.OUT/"validation-ctrl-0.json",dict(meta=m,rows=rows))
        with self.assertRaises(ValueError):
            ev.summarize(lab.OUT,tri.ARMS)
