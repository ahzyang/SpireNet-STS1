"""Retrospective split. Old CF19-R2 public mechanism holdout only. No model loads."""
from spec import *
from panel_stats import exact
def check():
    d=R.parent/'SpireNet-CF19B/results/cf19';f=d/'hold.npy'
    need(sha(d/'bank.json')=='0e07a44f36cdf16228431c56105fbe9a937968a61003dc603936e49f48fa8de7','R2 hash')
    need(sha(f)==read(d/'bank.json')['hashes']['hold'],'R2 hold')
    x=np.load(f,allow_pickle=False)
    a,b=[read(d/f'hold_{arm}_386.json') for arm in ('base','pair')]
    need(a['bank']==b['bank']==sha(d/'bank.json'),'binding')
    z=defaultdict(Counter);seeds=defaultdict(set)
    for r,v,w in zip(x,a['margins'],b['margins'],strict=True):
        sg='strong' if r['weight']==1 else 'weak'
        left,right=(r['win'],r['lose']) if r['top'] else (r['lose'],r['win'])
        cat=kind(r['obs'],int(left),int(right)) or 'obs_tie'
        side='S' if r['top'] else 'alt'
        source='T' if r['teacher'] else 'second'
        for k in (sg,sg+'/'+side,sg+'/'+source,sg+'/'+source+'/'+side,sg+'/'+source+'/'+side+'/'+cat):
            q=z[k];seeds[k].add(int(r['seed']))
            q['n']+=1;q['base']+=int(v>0);q['pair']+=int(w>0)
            q['gained']+=int(w>0>=v);q['lost']+=int(v>0>=w)
    for k,v in z.items():v['seeds']=len(seeds[k])
    need(z['strong']['n']==112 and z['weak']['n']==512,'invalid counts')
    save(R/'retained.json',dict(definition='Unweighted local pairs. Seeds may contribute multiple rows. alt means S did not win; T means teacher alternative.',table=z))
    for k in sorted(z):
        if k.startswith('strong') and k.count('/')<=2:print(k,dict(z[k]))
if __name__=='__main__':check()
