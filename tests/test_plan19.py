import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

import plan19 as p
import plan19_eval as ev
from spire1.expand import ExpandedTurn


class PlanATests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.old = self.root/"old"
        self.old.mkdir()
        (self.old/"amd19.py").touch()
        self.run = self.root/"run"
        self.run.mkdir()
        (self.run/"latest.pt").touch()
        self.out = self.root/"out"
        self.out.mkdir()

    def test_stages_and_panels(self):
        self.assertEqual([p.stage(n) for n in (0,99,100,499,500)],
                         ["heads","heads","heads+top","heads+top","all"])
        self.assertEqual(p.checkpoints(50),[1000194048,1005019136,1010077696,1025019904,1050001408])
        for budget in p.BUDGETS:
            marks = p.checkpoints(budget)
            self.assertTrue(all(s%77824==0 for s in marks))
            self.assertEqual(marks[-1]//1000000,1000+budget)
            self.assertFalse(p.panels(p.SMOKE,budget))
            self.assertEqual(sum("test-full" in p.panels(s,budget) for s in marks),int(budget>=50))
        self.assertEqual(p.panels(1050001408,100),["dev-full"])

    def test_controller_resume_at_boundary(self):
        args=SimpleNamespace(action="run",budget=50,resume_paused=False,conservative=False)
        marks=p.checkpoints(50)
        pos=marks[2]
        calls=[]
        def child(script,*argv):
            nonlocal pos
            if script=="plan19.py":
                for key in p.panels(pos,50):
                    (self.out/str(pos)/(key+".json")).touch()
                calls.append(("eval",pos))
            else:
                self.assertIn("--fast",argv)
                pos=int(argv[argv.index("--target-steps")+1])
                calls.append(("train",pos))
        def archive(run,folder,mark):
            folder.mkdir(exist_ok=True)
        flag=self.run/"DRAIN"
        flag.touch()
        with patch.object(p,"current",side_effect=lambda r:(pos,pos)),patch.object(p,"child",side_effect=child), \
             patch.object(p,"fetch_reference"),patch.object(p,"archive",side_effect=archive), \
             patch.object(p,"report"),patch.object(p.shutil,"disk_usage",return_value=SimpleNamespace(free=10**11)):
            p.run_plan(self.old,self.run,self.out,args)
            self.assertFalse(calls)
            self.assertTrue(flag.exists())
            args.resume_paused=True
            p.run_plan(self.old,self.run,self.out,args)
            self.assertEqual(calls,[("eval",marks[2]),("train",marks[3]),("eval",marks[3]),
                                    ("train",marks[4]),("eval",marks[4])])
            args.resume_paused=False
            calls.clear()
            p.run_plan(self.old,self.run,self.out,args)
            self.assertFalse(calls)

    def test_interrupted_evaluation_and_paired_sign(self):
        start=62000000
        baseline=[dict(seed=i,won=0,floor=22,truncated=0) for i in range(start,start+512)]
        flag=self.run/"DRAIN"
        seen=set()
        def play(model,seeds,*args):
            self.assertFalse(set(seeds)&seen)
            seen.update(seeds)
            if len(seen)==128:
                flag.touch()
            return [dict(seed=i,won=True,floor=51,truncated=i==start) for i in seeds]
        def evaluate():
            return ev.evaluate(self.out,None,1050001408,"dev-full",baseline,play,flag)
        with self.assertRaises(InterruptedError):
            evaluate()
        self.assertTrue((self.out/"dev-full.partial").exists())
        flag.unlink()
        result=evaluate()
        self.assertEqual(len(seen),512)
        self.assertEqual((result["mean_floor"],result["floor_diff"],result["wins"],result["cuts"]),(51,29,511,1))
        self.assertEqual(evaluate(),result)
        reverse=ev.summary(baseline,result["rows"],True)
        self.assertEqual(reverse["win_pp"],result["win_pp"])
        self.assertEqual(reverse["floor_diff"],29)
        self.assertEqual(reverse["mean_floor"],22)

    def test_disabled_heads_are_independent(self):
        net=SimpleNamespace(turn=ExpandedTurn(32,1))
        head=net.turn
        outputs=[head.final[-1],head.pair.score,head.memory.build[-1],head.memory.route[-1]]
        with torch.no_grad():
            for i,key in enumerate(ev.HEADS):
                for layer in outputs:
                    layer.weight.fill_(1)
                ev.disable(net,key)
                self.assertEqual([j for j,l in enumerate(outputs) if not l.weight[0].any()],[i])
                self.assertTrue(head.final[-1].weight[1:].all())
            ev.disable(net,"off")
            self.assertTrue(head.bypass)

    def test_stats_and_report(self):
        session=dict(wall_s=100,wall_sps=3000,stop=12870,start=12850)
        (self.run/"amd_sessions.jsonl").write_text(json.dumps(session)+"\n")
        row=dict(steps=p.SMOKE,ema_steps=125335,trained_rows=70000,
                 **{"expand_grad_"+k:.001 for k in ev.HEADS})
        (self.run/"train.jsonl").write_text(json.dumps(row)+"\n")
        p.report(self.run,self.out,50,p.SMOKE)
        stats=p.read(self.out/"progress.json")
        self.assertEqual(stats["optimizer_updates"],20)
        self.assertEqual(stats["eta_basis_sps"],3000)
        self.assertEqual(stats["last_minibatches_with_gradient"]["target"],1)

    @unittest.skipUnless(ev.ARCHIVE.is_file(),"optional public 1B result file")
    def test_real_reference(self):
        for label,n,w,avg in [("dev",512,416,47.85546875),("test",2048,1600,47.55419921875)]:
            rows=ev.reference(label)
            self.assertEqual((len(rows),sum(r["won"] for r in rows)),(n,w))
            self.assertAlmostEqual(sum(r["floor"] for r in rows)/n,avg)
