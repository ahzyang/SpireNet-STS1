"""Read-only retrospective. Does not run controllers, models or simulations."""
from spec import *
from panel_stats import exact,bootstrap
import csv
def compare(left,right):
    y=np.array(left,dtype=int)-np.array(right,dtype=int)
    u=int((y>0).sum());v=int((y<0).sum());both=int(np.dot(left,right))
    return dict(n=len(y),both=both,neither=len(y)-u-v-both,left=u,right=v,net=u-v,pp=100*float(y.mean()),
        p=exact(u,v),ci=(np.quantile(bootstrap(y[:,None]),[.025,.975])*100).tolist())
def hist():
    old=A/'results'
    wide=list(csv.DictReader((old/'paired.csv').open('r',encoding='utf-8-sig')))
    arms=('SS','TT','TS','ST')
    need(len(wide)==8192 and [int(r['seed']) for r in wide]==[a.sparse('formal',i) for i in range(8192)],'A1 panel')
    files={};ab=Counter();first=defaultdict(Counter)
    for i in range(64):
        block={}
        for k in arms:
            name=key('formal',i,k)
            p=old/'blocks'/(name+'.jsonl')
            h=sha(p);need(read(old/'chain'/(name+'.json'))['hash']==h,'A1 integrity')
            files[name]=h
            block[k]=[json.loads(q) for q in p.read_bytes().splitlines()]
            a.validate(block[k],a.seeds('formal',i),k,W)
            for n,v in enumerate(block[k]):
                r=wide[i*128+n]
                need(str(v['seed'])==r['seed'] and all(str(v[f])==r[k+'_'+f] for f in ('won','cut','steps','act','floor','action_sha')),'A1 wide values')
                need(digest(bytes.fromhex(v['actions']))==v['action_sha'],'A1 action hash')
        for s,t,c,n in zip(*[block[k] for k in arms],strict=True):
            item=''.join(str(x['won']) for x in (s,t,c,n))
            ab[item]+=1
            # Grouping only. Full combat-policy change does not isolate a particular first move.
            aa,bb=(bytes.fromhex(q['actions']) for q in (s,c))
            pair=next(((x,y) for x,y in zip(aa,bb) if x!=y),None)
            if pair:
                x,y=pair
                g='potion' if is_p(x) or is_p(y) else 'select' if max(x,y)>80 else 'end' if 80 in pair else 'card'
            else:g='identical'
            v=first[g];v['n']+=1;v['S']+=int(s['won']>c['won']);v['T']+=int(c['won']>s['won'])
    ws={k:[int(r[k+'_won']) for r in wide] for k in arms}
    out=dict(a1_hash=digest(encode(files)),wide=sha(old/'paired.csv'),joint_order=arms,joint=ab,first_raw=first,
          a1={l+'-'+r:compare(ws[l],ws[r]) for l,r in [('TT','SS'),('TS','SS'),('TS','ST'),('TT','TS'),('ST','SS')]})
    cf=R.parent/'SpireNet-CF19B/results/cf19'
    panels={};cfile={}
    for k,step in [('base',1112338432),('pair',1112338432),('start',1082298368),('T',3800085888)]:
        file=cf/f'validation-{k}-{step}.json';z=read(file);cfile[k]=sha(file)
        need(z['meta']['label']==k and [r['seed'] for r in z['rows']]==list(range(91720000,91722048)),'CF panel')
        panels[k]=[r['won'] for r in z['rows']]
    out.update(cf_hash=cfile,cf={l+'-'+r:compare(panels[l],panels[r]) for l,r in [('pair','base'),('base','start'),('pair','start'),('T','start')]},
        cf_joint_order=list(panels),cf_joint=Counter(''.join(map(str,x)) for x in zip(*panels.values(),strict=True)),
        cf_hold={k:read(cf/f'hold_{k}_386.json')['metrics'] for k in ('base','pair')})
    save(R/'retrospective.json',out)
    print(json.dumps({k:v for k,v in out.items() if k in ('joint','a1','first_raw','cf','cf_joint')}))
if __name__=='__main__':hist()
