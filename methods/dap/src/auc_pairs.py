"""Paired fold-stratified video bootstrap for the sparse ROI AUROC differences.
Resample the video, not the ROI. A positive and a negative from one video share a weight.
Skip replicates where a required sign vanishes, and report how many remain.
"""
from study_robust import *
def win_matrix(rows,vids):
    index={v:j for j,v in enumerate(vids)}
    def build(y):
        s=[r for r in rows if int(r['y'])==y]
        labels=np.array([index[r['video']]for r in s])
        m=np.eye(len(vids))[labels]
        m=m/np.maximum(1,m.sum(axis=0))
        return m,np.array([float(r['score']) for r in s])
    p,pos=build(1);n,neg=build(0)
    win=(pos[:,None]>neg)+.5*(pos[:,None]==neg)
    return p.T@win@n,p.sum(axis=0),n.sum(axis=0)
def run_ci(loc):
    _,root=paths(ROOT/'results' if loc else None)
    folder=root/'1_norm'
    by=defaultdict(list)
    for r in tab(folder/'details.csv'):
        if r['kind']!='same_object_negative':by[r['concept'],r['fold'],r['method']].append(r)
    rng=np.random.default_rng(61127);results=[]
    for row in tab(folder/'overview.csv'):
        c=row['concept'];folds=[]
        for h in 'ABC':
            rr=by[c,h,'raw']
            vids=sorted({r['video']for r in rr})
            if len(set(r['y'] for r in rr))!=2:continue
            n=len(vids)
            w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),10000)])
            scores={}
            for method in ['raw','norm','cos','other']+['matched'+str(i) for i in range(5)]:
                mat,p,z=win_matrix(by[c,h,method],vids)
                denom=(w@p)*(w@z)
                numer=np.sum((w@mat)*w,axis=1)
                scores[method]=np.divide(numer,denom,out=np.full_like(numer,np.nan),where=denom>0)
            scores['matched']=np.mean([scores['matched'+str(i)]for i in range(5)],axis=0)
            folds.append(scores)
        for method in ['matched','norm','cos','other']:
            x=np.mean([s['raw']-s[method]for s in folds],axis=0)
            assert np.isclose(x[0],float(row['raw_auc'])-float(row[method+'_auc']))
            y=x[1:];y=y[np.isfinite(y)]
            lo,hi=np.quantile(y,[.025,.975])
            results.append(dict(concept=c,reference=method,valid_folds=len(folds),valid_replicates=len(y),
                delta=x[0],low=lo,high=hi))
    table(folder/'auc_pairs.csv',results)
    for ref in ['matched','norm','cos','other']:
        keep=[r for r in results if r['reference']==ref]
        print(ref,'positive',','.join(r['concept']for r in keep if r['low']>0),
              'negative',','.join(r['concept']for r in keep if r['high']<0),min(r['valid_replicates']for r in keep))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--local',action='store_true')
    run_ci(p.parse_args().local)
