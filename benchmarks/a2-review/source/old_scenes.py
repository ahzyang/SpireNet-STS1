"""Exploratory CF19-R2 old bank, not used by the A2 controller."""
from spec import *
from panel_stats import bootstrap
def main():
    d=R.parent/'SpireNet-CF19B/results/cf19'
    need(sha(d/'bank.json')=='0e07a44f36cdf16228431c56105fbe9a937968a61003dc603936e49f48fa8de7','bank')
    h=read(d/'bank.json')['hashes']
    f=defaultdict(lambda:defaultdict(list))
    seeds={};counts={}
    for split in ('train','hold'):
        file=d/(split+'.npy')
        need(sha(file)==h[split],'file hash')
        values=np.load(file,allow_pickle=False,mmap_mode='r')
        seeds[split]=set();cnt=Counter()
        for r in values:
            sd=int(r['seed']);seeds[split].add(sd)
            cnt['all']+=1;cnt['strong']+=int(r['weight']==1)
            if not r['teacher']:continue
            cnt['real_T']+=1
            sg='strong' if r['weight']==1 else 'weak'
            x=r['obs'];a,b=(int(r['win']),int(r['lose'])) if r['top'] else (int(r['lose']),int(r['win']))
            cat=kind(x,a,b)
            if not cat:
                cnt['equivalent']+=1;continue
            cnt[sg+'_valid']+=1
            room=contexts(x)[1];act='a'+str(int(x[4]))
            for label in ('all',act,room,cat,act+'_'+room,cat+'_'+room,cat[0],('low' if x[0]*2<=x[1] else 'high'),('uniform' if r['uniform'] else 'prioritized')):
                f[split+'/'+sg+'/'+label][sd].append(1 if not r['top'] else -1)
        counts[split]=cnt
    need(not seeds['train']&seeds['hold'],'parent overlap')
    results={}
    for k,bag in f.items():
        means=np.array([np.mean(v) for v in bag.values()])
        sides=Counter(a for v in bag.values() for a in v)
        n=len(bag);cut=None
        if n>=8 and len(set(means))>1:
            cut=np.quantile(bootstrap(means[:,None],reps=5000),[.025,.975]).tolist()
        results[k]=dict(seeds=n,S=sides[-1],T=sides[1],net_seed_mean=float(means.mean()),ci=cut,seed_T=int((means>0).sum()),seed_S=int((means<0).sum()),seed_balanced=int((means==0).sum()))
    save(R/'historical_scenes.json',dict(sources=h,counts=counts,results=results))
    print(counts)
    for slug in ['all','C','P','C_card','C_target','C_Tend','C_Send','C_select','P_Tuse','P_Suse','P_both','P_drop','a2_elite','a3_boss','low','high','uniform','prioritized']:
        print(slug,end=' ')
        for group in ['train/strong','hold/strong','train/weak','hold/weak']:
            v=results.get(group+'/'+slug)
            if v:print('%d:%d (%d,%+.3f)'%(v['T'],v['S'],v['seeds'],v['net_seed_mean']),end=' ')
            else:print('-',end=' ')
        print()
if __name__=='__main__':main()
