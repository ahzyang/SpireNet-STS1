"""Post-close audit, no device initialization or simulation."""
from spec import *
import datetime as dt,statistics
def stamp(t):
    return dt.datetime.fromtimestamp(t).astimezone().isoformat(timespec='seconds')
def summary(x):
    if not x:return None
    y=sorted(x);return {'min':y[0],'median':statistics.median(y),'p95':y[int(.95*len(y))],'max':y[-1]}
def audit():
    b=read(B);reg=read(REG);r=read(O/'report.json')
    need(r['hashes']==dict(registration=sha(REG),budget=sha(B)) and b==r['budget'] and b['status']=='insufficient_time','state')
    need(b['seal']==sha(REG) and not b.get('core_complete') and b['progress']==dict(count=0,head=b['seal']) and len(r['pending'])==6,'progress')
    need(not PLAN.exists() and not RULE.exists() and not (O/'blocks').exists() and not (O/'chain').exists(),'no results expected')
    need(not any((L/f).exists() for f in ('attempts.jsonl','launch.jsonl','amd.jsonl','runtime.jsonl')),'unexpected activity')
    need(START==b['start']==reg['start'] and b['deadline']==START['wall']+28800 and 26400<=b['elapsed']<26405,'clock')
    need(read(O/('exit-'+b['token']+'.json'))==b['last'] and b['last']['reason']==b['status'],'last exit')
    need(all(sha(R/f)==h for f,h in reg['files'].items()),'registration files')
    need(all(sha(p)==W[k] for k,p in a.WEIGHTS.items()) and sha(a.PYD)==reg['simulator'],'assets')
    panels=read(R/'panels.json')
    xs=[x for k in CELLS for x in panels[k]]
    need(len(set(xs))==len(xs)==12288 and min(np.diff(xs))>=1537 and all([seed(k,i) for i in range(m)]==panels[k] for k,(_,m) in CELLS.items()),'panel isolation')
    old=[O/'preflight-173240',O/'preflight-184927']
    for j,(d,script) in enumerate(zip(old,['manual_preflight.py','manual_device.py'],strict=True)):
        q=read(d/'budget.json')
        need(q['start']==b['start'] and q['deadline']==b['deadline'] and q['status']=='error' and not q['progress']['count'],'old budget')
        need(sha(d/'budget.json')==b['manual'][j]['previous'] and sha(R/script)==b['manual'][j]['driver'],'continuation')
        for n in ('readiness.jsonl','workers.jsonl','startup.jsonl','preflight.jsonl'):
            with (L/n).open('rb') as src:need(src.read((d/n).stat().st_size)==(d/n).read_bytes(),'historical prefix')
    need('prelaunch headroom' in (L/'controller.err').read_text() and 'Expected one HIP device' in (L/'manual.err').read_text() and not (L/'device.err').stat().st_size,'failure details')
    first=[json.loads(f) for f in (L/'startup.jsonl').read_bytes().splitlines()]
    need(len(first)==2 and not a.health(first[0],True) and a.health(first[1],True),'worker headroom')
    start=[json.loads(f) for f in (L/'workers.jsonl').read_bytes().splitlines()]
    need(len(start)==3 and start[-1]['token']==b['token'],'dispatch')
    slices=[[],[],[]]
    with (L/'readiness.jsonl').open('rb') as src:
        for line in src:
            v=json.loads(line);j=sum(v['mono']>=x['mono'] for x in start[1:]);slices[j].append(v)
            need(v['ok']==a.health(v,True),'readiness mismatch')
    out=[]
    for j,records in enumerate(slices):
        n=len(records);longest=0.;src=None
        for v in records:
            if v['ok']:
                if src is None:src=v['mono']
                longest=max(longest,v['mono']-src)
            else:src=None
        fields={k:summary([x[k] for x in records]) for k in ('ram_free_mib','commit_free_mib','free_mib','edge_c','hotspot_c','used_mib')}
        out.append(dict(start=stamp(records[0]['wall']),end=stamp(records[-1]['wall']),elapsed=records[-1]['mono']-records[0]['mono'],
            n=n,passed=sum(x['ok'] for x in records),longest=longest,threshold=v['required'],
            commit_low=sum(x['commit_free_mib']<13312 for x in records),ram_low=sum(x['ram_free_mib']<4608 for x in records),stats=fields))
    need(out[-1]['longest']<60,'missed startup')
    facts=dict(registration=sha(REG),budget=sha(B),start=stamp(START['wall']),deadline=stamp(b['deadline']),end=stamp(b['finished']['wall']),
        worker_checks=first,readiness=out,episodes=0,training=0,completed=False,locked=False,dispatched_gpu_blocks=0,manual_preflight_resumptions=2,
        automatic_restarts=0,blocks=0,actual_model_memory=None,core_complete_field_present='core_complete' in b,
        status=b['status'],initial_deadline_preserved=True,old_record_prefixes_verified=True,files_verified=len(reg['files']))
    print(json.dumps(facts,ensure_ascii=False))
    return facts
if __name__=='__main__':
    f=audit()
    if (O/'audit.json').exists():need(read(O/'audit.json')==f,'audit changed')
    else:save(O/'audit.json',f)

