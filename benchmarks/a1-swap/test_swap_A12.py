"""Offline tests only. Never import the simulator, load weights or call any reset."""
import unittest,tempfile,sys,math
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
import swap_eval_A12 as s
import panel_stats as ps
torch.set_num_threads(1)

class Cases(unittest.TestCase):
    def setUp(self):
        self.x=torch.zeros((4,1761));self.x[:,7]=torch.tensor([1,1,0,0])
        self.x[:,6]=torch.tensor([9,9,4,1])
        self.mask=torch.zeros(4,146,dtype=torch.bool);self.mask[:,[0,1,75]]=True
        self.z={}
        for k in 'ST':
            z=torch.full(self.mask.shape,-torch.inf);z[self.mask]=1.
            if k=='T':z[:,1]=2;z[1,75]=3
            self.z[k]=dict(legal=self.mask.clone(),logits=z)
    def choose(self,a):return s.choose(torch,a,self.x,self.mask,self.z)
    def test_partitions(self):
        expected=dict(TS=[1,75,0,0],ST=[0,0,1,1],TSS=[1,0,0,0],STS=[0,75,0,0],
            TST=[1,0,1,1],STT=[0,75,1,1],G=[0,0,1,0],M=[0,0,0,1])
        for a,z in expected.items():
            self.assertEqual([r[0] for r in self.choose(a)],z)
        self.assertEqual(s.classify(True,9,50,0),'P')
        self.assertEqual(s.classify(False,8,79,0),'G')
        self.assertEqual(s.classify(True,9,145,81),'C')
        self.assertRaises(ValueError,s.classify,False,11,0,0)
    def test_single_equivalence_and_tie(self):
        for k in 'ST':
            single=s.choose(torch,k*2,self.x,self.mask,{k:self.z[k]})
            self.assertEqual([x[0] for x in single],[x[0] for x in self.choose('all'+k)])
        self.assertEqual(self.choose('allS')[0][0],0)
    def test_empty(self):self.assertEqual(s.choose(torch,'SS',[],None,None),[])
    def test_reorder(self):
        order=[2,0,3,1];expected=self.choose('ST')
        z={a:{k:v[order] for k,v in net.items()} for a,net in self.z.items()}
        self.assertEqual(s.choose(torch,'ST',self.x[order],self.mask[order],z),[expected[i] for i in order])
    def test_bad_mask(self):
        self.z['T']['legal'][0,0]=False
        self.assertRaises(ValueError,self.choose,'TS')
    def test_nonfinite(self):
        self.z['T']['logits'][0,0]=torch.nan
        self.assertRaises(ValueError,self.choose,'ST')
    def test_illegal_logit(self):
        self.z['S']['logits'][1,33]=1.
        self.assertRaises(ValueError,self.choose,'TS')
    def test_empty_legal(self):
        self.mask[:]=False
        self.assertRaises(ValueError,self.choose,'TS')
    def test_semantic(self):
        x=np.zeros(1761)
        self.assertFalse(s.semantic(x,0,5));self.assertTrue(s.semantic(x,1,5))
        x[1253]=1;self.assertTrue(s.semantic(x,0,5))
    def test_cache(self):
        c={}
        for i in range(13):s.remember(c,(bytes([i]),b'key'),i)
        self.assertEqual(len(c),12);self.assertNotIn((bytes([0]),b'key'),c)
        self.assertNotIn((bytes([1]),b'KEY'),c)
    def test_cap(self):
        self.assertEqual(s.outcome(False,True,4096),(0,1))
        self.assertEqual(s.outcome(True,True,4096),(1,0))
    def test_exact(self):
        self.assertEqual(ps.exact(0,0),1);self.assertEqual(ps.exact(6,0),.03125)
        self.assertEqual(ps.exact(0,6),.03125)
    def test_tiers(self):
        t={a:[64,64] for a in s.PILOT}
        self.assertEqual(s.tier(t,40000)['m'],3072)
        self.assertEqual(s.tier(t,25000)['n'],8192)
        self.assertEqual(s.tier(t,21000)['n'],6144)
        self.assertEqual(s.tier(t,19000)['n'],0)
        self.assertEqual(len(list(s.schedule(dict(n=8192,m=3072)))),424)
    def test_health(self):
        v=dict(edge_c=49,hotspot_c=60,free_mib=11000,used_mib=5304,ram_free_mib=5000,commit_free_mib=14000)
        self.assertTrue(s.health(v,True))
        for q in (None,float('nan'),0,100):
            self.assertRaises(ValueError,s.health,dict(v,hotspot_c=q))
        self.assertFalse(s.health(dict(v,ram_free_mib=4607),True))
        self.assertRaises(ValueError,s.health,dict(v,free_mib=849))
    def test_low(self):
        self.assertFalse(s.low(0,29.99,100)[1]);self.assertTrue(s.low(0,30,1023)[1])
        self.assertEqual(s.low(10,60,1024),(None,False))
    def test_recovery(self):
        b=dict(token='1',seal='x',recoveries=[])
        end=dict(token='1',seal='x',memory_flag=True,reason='memory',progress={})
        self.assertTrue(s.memory_ok(b,end,{}))
        for k,v in [('token','2'),('reason','manual'),('reason','disk'),('memory_flag',False)]:
            self.assertFalse(s.memory_ok(b,{**end,k:v},{}))
        self.assertFalse(s.memory_ok(dict(b,recoveries=[0]*4),end,{}))
    def test_expired(self):
        with patch.object(s,'elapsed',return_value=43021):
            self.assertLess(s.remain({'start':{}}),0)
    def test_json_recovery(self):
        with tempfile.TemporaryDirectory(dir=s.LOG) as w:
            p=Path(w)/'a.json';s.save(p,dict(n=1))
            (p.parent/'a.json.partial.test').write_bytes(b'{')
            self.assertEqual(s.read(p),{'n':1})
            self.assertRaises(ValueError,s.save,p,dict(n=1))
            s.save(p,dict(n=2),True);self.assertEqual(s.read(p),{'n':2})
    def test_order(self):
        self.assertRaises(ValueError,ps.validate,[dict(seed=2),dict(seed=1)],[1,2],'SS',{})
        self.assertRaises(ValueError,ps.validate,[dict(seed=1),dict(seed=1)],[1,1],'SS',{})
    def test_synthetic_spacing(self):
        v=[s.offset_seed('mock',j,0) for j in range(100)]
        self.assertGreaterEqual(min(np.diff(v)),1537)
    def test_factorial(self):
        panel={a:[dict(seed=i,won=int(i<n),cut=0,floor=i) for i in range(128)]
               for a,n in zip(s.CORE+s.EXTRA,[30,100,90,40,60,60,70,70,35,35])}
        z=ps.analyze(panel,True,reps=200)
        self.assertEqual(z['label'],'战斗优先')
        self.assertAlmostEqual(sum(z['effects'][a]['pp'] for a in ['combat','outside']),z['pairs']['TT-SS']['pp'])
        self.assertEqual(z['effects']['I']['pp'],0)
        self.assertEqual(len([q for q in z['pairs'].values() if 'holm' in q]),10)
        panel['ST'].reverse()
        self.assertRaises(ValueError,ps.analyze,panel,True,10)
    def test_chain_replay(self):
        with tempfile.TemporaryDirectory(dir=s.LOG) as w,patch.object(s,'OUT',Path(w)),patch.object(s,'LOG',Path(w)),patch.object(s,'PLAN',Path(w)/'plan.json'):
            run={'seal':'seal'}
            h,progress=s.replay(run)
            task=('pilot',0,'SS')
            p=s.block_path(task)
            s.write(p,b'uncommitted')
            self.assertEqual(s.replay(run)[0],{})
            self.assertFalse(p.exists())
            s.commit(task,[dict(changed=0)],'seal',s.time.monotonic(),progress)
            self.assertEqual(s.replay(run)[1],progress)
            self.assertRaises(ValueError,s.commit,task,[],'seal',0,progress)
            p.write_bytes(b'corrupt')
            self.assertRaises(ValueError,s.replay,run)
    def test_report(self):
        with tempfile.TemporaryDirectory(dir=s.LOG) as w,patch.object(s,'OUT',Path(w)),patch.object(s,'LOG',Path(w)),patch.object(s,'PLAN',Path(w)/'plan.json'),patch.object(s,'sparse',lambda phase,i:i+1):
            s.save(s.PLAN,dict(n=128,m=128))
            b=dict(status='complete',start=s.clock(),seal='test',plan_hash=s.sha(s.PLAN),run_id='fake',recoveries=[])
            prog=dict(head='test',count=0)
            for task in s.schedule(s.read(s.PLAN)):
                data=[dict(seed=i,arm=task[2],weights=s.W,won=int(i%3==0),floor=10,act=2,cut=0,boss={'act1_reached':1,'act1_passed':1},
                    zones={},actions='01',action_sha=s.digest(bytes([1])),steps=1,hit=0,miss=1,raw=0,semantic=0,assigned=0,
                    changed=0,elite=1,hp_loss=10,rest=1,smith=0,potions=0,discard=0) for i in s.seeds(*task[:2])]
                s.commit(task,data,prog['head'],s.time.monotonic(),prog)
            with patch.object(s,'analyze',lambda p,extra=False:ps.analyze(p,extra,reps=100)):
                s.summary(b)
            r=s.read(Path(w)/'report.json')
            self.assertEqual(r['core']['label'],'暂无法区分')
            self.assertEqual(r['exploratory']['n'],128)
    def test_rotation_arrival(self):
        with tempfile.TemporaryDirectory(dir=s.LOG) as root,patch.object(s,'OUT',Path(root)),patch.object(s,'LOG',Path(root)),patch.object(s,'PLAN',Path(root)/'plan'),patch.object(s,'sparse',lambda a,i:i):
            p={'count':0,'head':'a'}
            with patch.object(s,'match',wraps=s.match) as calls:
                for task in s.schedule():
                    rows=[dict(seed=i,actions='01',action_sha=s.digest(bytes([1])),won=0,cut=0,floor=1,arm=task[2],weights=s.W,hit=0,miss=1,steps=1,changed=1) for i in s.seeds(*task[:2])]
                    s.check_ready(task,rows)
                    s.commit(task,rows,p['head'],s.time.monotonic(),p)
                self.assertEqual(calls.call_count,4)
                task=('pilot',1,'SS')
                rows[0]['actions']='02'
                self.assertRaises(ValueError,s.check_ready,task,rows)
    def test_no_env(self):self.assertNotIn('sts_env',sys.modules)
if __name__=='__main__':unittest.main(verbosity=2)

