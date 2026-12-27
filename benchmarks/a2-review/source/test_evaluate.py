import unittest
from evaluate import *
class Report(unittest.TestCase):
    def row(self,i,w):
        return dict(seed=i,won=int(w),floor=51 if w else 33,cut=0,act=3 if w else 2)
    def test_swap(self):
        v={k:[self.row(i,i<n) for i in range(128)] for k,n in zip(ARMS,[70,95,74,105])}
        x=swapstats(v,100)
        self.assertEqual(x['TSS-STS']['left'],21)
        self.assertEqual(x['TSS-STS']['right'],0)
        self.assertAlmostEqual(x['I']['pp'],6*100/128)
        self.assertAlmostEqual(x['C']['pp'],28*100/128)
        self.assertLess(x['TSS-SS']['holm'],.05)
        v['SS'].reverse()
        self.assertRaises(ValueError,swapstats,v,100)
    def test_confirm(self):
        v=[]
        for i in range(128):
            r=self.row(i,i>=6);r['probes']=[]
            if i<32:
                r['probes']=[dict(rules=['T'],cat='a',same=False,act=2,room='elite',tick=i,s=1,t=2,
                    S=dict(self.row(i,i>=6),local='pass',parent_same=True),T=dict(self.row(i,1),local='pass'))]
            v.append(r)
        x,wide=final_stats(v,'T',100)
        self.assertEqual(x['full']['n'],128)
        self.assertEqual(x['hit']['n'],32)
        self.assertEqual(x['full']['p'],.03125)
        self.assertEqual(x['hit']['pp'],4*x['full']['pp'])
        self.assertEqual(len(wide),128)
        self.assertRaises(ValueError,final_stats,v,'W',100)
    def test_empty(self):
        r=dict(self.row(0,1),probes=[])
        x,w=final_stats([r],'T',100)
        self.assertIsNone(x['hit'])
        self.assertIsNone(x['full']['ci'])
        self.assertEqual(x['full']['p'],1)
if __name__=='__main__':unittest.main(verbosity=2)

