"""Review known local registration headers only. No final test data or weight deserialization."""
import sys,json,re,time,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent
db=R/'ledger.json'
import os
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
allowed={'manifest.json','plan.json','locked_plan.json','budget.json','panels.json','seeds.json','seed_ranges.json','registration.json','gpu_plan.json','panels-dev.json','bank.json','summary.json','queue.json'}
def audit():
    base=int(os.environ['A2_PRIVATE_ORIGIN'])
    lo,hi=base-1024,base+12288*2048+1023
    files={};hits=[];ranges=[];train={}
    roots=['SpireNet-'+a for a in ('A1','CF19','CF19B','Lag19','Plus','STS1','STS1-19M','STS1-19M-633M','Triple19')]
    def walk(x,tag,path=''):
        if isinstance(x,dict):
            for k,j in [('first','last'),('first_seed','last_seed'),('seed_start','seed_end'),('start_seed','end_seed'),('seed_lo','seed_hi'),('seed_min','seed_max')]:
                a,b=x.get(k),x.get(j)
                if isinstance(a,int) and isinstance(b,int):
                    ranges.append((tag,a,b))
                    if a<=hi and b>=lo:hits.append((tag,k,j))
            for k,t in x.items():
                if k in ('ranges','seed_ranges') and isinstance(t,list):
                    for item in t:
                        if isinstance(item,list) and len(item)==2 and all(isinstance(a,int) for a in item):
                            a,b=item;ranges.append((tag,a,b))
                            if a<=hi and b>=lo:hits.append((tag,k))
                walk(t,tag,path+'/'+k)
        elif isinstance(x,list):
            for t in x:walk(t,tag,path)
        elif isinstance(x,int) and lo<=x<=hi:hits.append((tag,path))
        elif isinstance(x,str) and re.search('seed|range|panel',path,re.I):
            for m in re.findall(r'(?<!\d)\d{10}(?!\d)',x):
                if lo<=int(m)<=hi:hits.append((tag,path))
    for root in roots:
        d=R.parent/root
        src=d/('snapshot' if root=='SpireNet-A1' else '.')/'spire1/train.py'
        if src.is_file():
            train[root]=dict(hash=sha(src),bands=[s.strip() for s in src.read_text('utf8').splitlines() if 'args.seed' in s and '000' in s])
        candidates=[d/'manifest.json',d/'registration.json',d/'registration-A12.json']
        if (d/'results').exists():
            candidates.extend(f for f in (d/'results').rglob('*.json') if f.name in allowed)
        for f in candidates:
            if not f.is_file() or any(s in str(f).lower() for s in ('blind','盲','sealed','secret','private','hidden','4096final','final4096','final_test')):continue
            name=str(f.relative_to(R.parent)); files[name]=sha(f)
            walk(json.loads(f.read_text('utf-8-sig')),name)
    assert len(files)>30 and len(ranges)>1
    return dict(files=files,ranges=ranges,training=train,flags=hits,buffered=[lo,hi],owner_clear=True,
        basis="Owner confirmation + local non-blind planning and range records only. No external certificate or proof of complete historical coverage.")
if __name__=='__main__':
    rec=audit()
    print(len(rec['files']),len(rec['ranges']),rec['flags'],{k:v['bands'] for k,v in rec['training'].items()})
    if rec['flags']:sys.exit('review required')
    rec.update(time=time.time())
    with db.open('x',encoding='utf8') as f:json.dump(rec,f,ensure_ascii=False,indent=1)
