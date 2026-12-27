"""Offline tests. Synthetic observations only. Historical tests use A2 temp directory."""
import unittest
from unittest.mock import patch
from spec import *
from runner import validate_block,verify_source
from branches import local_state
from test_swap_A12 import Cases
class A2(unittest.TestCase):
    def setUp(self):
        self.x=np.zeros(1761);self.x[[0,1,4,7,8,17,18,1253,1259]]=[12,76,2,1,4,7,7,101,102]
    def test_equiv(self):
        x=self.x
        self.assertIsNone(kind(x,50,55));self.assertIsNone(kind(x,75,76))
        self.assertEqual(kind(x,50,56),'P_both')
        self.assertEqual(kind(x,1,0),'C_target')
        self.assertEqual(kind(x,5,0),'C_card')
        x[1259]=101
        self.assertIsNone(kind(x,5,0))
        x[1731]=1;self.assertEqual(kind(x,5,0),'C_card')
        x[7]=0;self.assertIsNone(kind(x,51,75))
    def test_category(self):
        self.assertEqual([kind(self.x,l,r) for l,r in [(0,50),(50,0),(0,75),(80,0),(0,80),(145,83)]],
                          ['P_Tuse','P_Suse','P_drop','C_Send','C_Tend','C_select'])
        self.assertEqual(contexts(self.x),['any','elite','a2','low'])
    def test_local(self):
        class Env:
            done=False;lost=False;won=False
            def observe(f):return self.x
        e=Env()
        self.assertIsNone(local_state(e,120))
        self.assertEqual(local_state(e,4096),'cut')
        self.x[7]=0;self.assertEqual(local_state(e,140),'pass')
        self.x[0]=0;e.done=e.lost=True;self.assertEqual(local_state(e,200),'death')
    def test_selection(self):
        q=dict(rules=['C_card@any'],same=False,S={'local':'pass'},T={'local':'death'})
        rows=[dict(probes=[q]) for _ in range(120)]
        self.assertEqual(select_rule(rows)['direction'],'S')
        self.assertEqual(select_rule([dict(probes=[])])['direction'],'undirected')
        self.assertRaises(ValueError,select_rule,[dict(probes=[q,q])])
    def test_seeds(self):
        seq=[seed(k,j) for k,(_,n) in CELLS.items() for j in range(n)]
        self.assertEqual(len(set(seq)),12288)
        self.assertGreaterEqual(min(np.diff(seq)),1537)
        self.assertRaises(ValueError,seed,'final',3840)
        self.assertRaises(ValueError,seed,'swap',-1)
    def test_plan(self):
        times={a:100 for a in ARMS+('discover','confirm')}
        plan=lock_size(times,24000)
        self.assertLessEqual(plan['planned_cost'],21600)
        self.assertFalse(lock_size(times,1600)['viable'])
        self.assertEqual(len(list(tasklist(plan))),6+sum(plan[k]//128*v for k,v in [('swap',4),('local',1),('final',1)]))
        self.assertEqual(len(set(tasklist(plan))),len(list(tasklist(plan))))
    def test_clock(self):
        with patch('spec.elapsed',return_value=28620):
            self.assertEqual(reason(),'timeout')
        self.assertEqual(START['wall'],1798309765)
    def test_pairing(self):
        self.assertRaises(ValueError,validate_block,[],('pilot',0,'SS'))
        self.assertEqual(a.LOG,R/'logs')
        self.assertEqual(a.OUT,R/'results')
    def test_seals(self):verify_source()
if __name__=='__main__':unittest.main(verbosity=2)

