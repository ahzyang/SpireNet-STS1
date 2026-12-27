"""Post-close tests. Synthetic frames and device metadata. No ROCm context, model, simulator or evaluation."""
import sys,os,unittest,types
from unittest.mock import patch
import manual_device as entry
from spec import *
import branches
import spire1.amd_windows as amd
from spire1 import devices
class Synthetic:
    def __init__(self):self.j=0;self.flags=[];self.done=False;self.won=False;self.lost=False
    def reset(self,seed,asc,final,hero):self.seed=seed
    def clone(self):
        import copy
        return copy.deepcopy(self)
    def mask(self):
        m=np.zeros(146,dtype='uint8');m[[0,5,50,80]]=1;return m
    def observe(self):
        x=np.zeros(1761,dtype='float32');x[[0,1,3,4,5,6,7,8,17,1253,1259]]=[20,70,16,2,10,9,1,4,3,6,7]
        x[901]=self.j
        if self.j>=2:x[7]=0;x[6]=2
        if self.lost:x[0]=0
        return x
    def step(self,a):
        self.flags.append(a);self.j+=1
        if self.j==3:self.done=True;self.won=self.flags[0]==50;self.lost=not self.won
        return True
    def episode(self):
        return dict(actions=self.flags,won=self.won,seed=self.seed,ascension=10,final_act=False,steps=self.j,floor=16,act=2,potions_used=int(50 in self.flags))
def synthetic_actions(bundle,frames,mixed):
    for x,m,key,cache in frames:
        cache[key]=(0,50) if mixed and x[7] else (5,5)
class Offline(unittest.TestCase):
    def test_environment(self):
        self.assertEqual(devices.ALLOWED,(0,))
        self.assertEqual(os.environ['SPIRE_PUBLIC_GPUS'],'0')
        self.assertEqual(os.environ['TORCH_BLAS_PREFER_HIPBLASLT'],'1')
        self.assertNotIn('sts_env',sys.modules)
        self.assertNotIn('torch',sys.modules)
    def test_guard(self):
        ns=types.SimpleNamespace
        info=ns(name=amd.NAME,pci_bus_id=4,pci_device_id=0)
        gpu=ns(device_count=lambda:1,get_device_properties=lambda index:info,is_bf16_supported=lambda **kw:True,
               mem_get_info=lambda index:(13000*2**20,16304*2**20))
        fake=ns(__version__='MOCK',version=ns(hip='MOCK'),cuda=gpu)
        with patch.dict(sys.modules,{'torch':fake}):
            with patch.object(devices,'ALLOWED',(4,5,6)):
                self.assertRaisesRegex(RuntimeError,'Expected one HIP device',amd.verify,1)
            amd.verify(1)
            with patch.object(info,'name','WRONG'):
                self.assertRaisesRegex(RuntimeError,'Unexpected GPU',amd.verify,1)
            with patch.object(gpu,'device_count',lambda:2):
                self.assertRaisesRegex(RuntimeError,'Expected one HIP device',amd.verify,1)
    def test_two_pass_but_different_winner(self):
        with patch.object(branches,'decide',synthetic_actions):
            bundle=(None,types.SimpleNamespace(Env=Synthetic),None,None,lambda:None)
            data=branches.run_cf(bundle,[1,2],'P_Tuse@any')
            for r in data:
                self.assertEqual(r['hits'],2);self.assertEqual(len(r['probes']),1)
                q=r['probes'][0]
                self.assertEqual(q['tick'],0);self.assertEqual(q['T']['local'],'pass');self.assertEqual(q['S']['local'],'pass')
                self.assertEqual(q['T']['won'],1);self.assertEqual(q['S']['won'],0)
                self.assertEqual(q['T']['stop'],3)
    def test_unaffected(self):
        with patch.object(branches,'decide',synthetic_actions):
            bundle=(None,types.SimpleNamespace(Env=Synthetic),None,None,lambda:None)
            data=branches.run_cf(bundle,[1],'C_target@any')
            self.assertEqual(data[0]['probes'],[])
            self.assertEqual(data[0]['won'],0)
    def test_replay_and_local_stop(self):
        with patch.object(branches,'decide',synthetic_actions):
            bundle=(None,types.SimpleNamespace(Env=Synthetic),None,None,lambda:None)
            data=branches.run_cf(bundle,[1])
            q=data[0]['probes'][0]
            self.assertEqual(q['S']['local_at'],2)
            self.assertEqual(q['T']['stop'],2)
            self.assertEqual(q['rules'],['P_Tuse@any','P_Tuse@elite','P_Tuse@a2','P_Tuse@low'])
            q['obs_hash']='corrupt'
            with self.assertRaises(ValueError):next(branches.forks(bundle,data,False))
if __name__=='__main__':unittest.main(verbosity=2)
