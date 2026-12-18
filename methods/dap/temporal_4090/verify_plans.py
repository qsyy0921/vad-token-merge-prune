"""Read-only validation of all primary conditions and optional extra methods on the same test inputs."""
from diagnostics import *
from supplement import MORE,EX
from policy import budgets
def verify():
    folds,meta=cohort();out=[]
    b=weights_x().astype('f')
    events=defaultdict(list)
    for r in tab(ROOT/'data/binding_events.csv'):events[r['video']].append((int(r['start']),int(r['end'])))
    orig={(r['video'],r['method'],int(r['k'])):r for r in tab(A/'video_mask.csv')}
    tested=0
    for v in sorted(folds):
        p,m=load(v);ns=p['ns'].reshape(-1,2)
        with np.load(EX/'plans'/f'{v}.npz') as q:
            assert np.array_equal(p['ns'],q['ns'])and str(q['fold'])==folds[v]
            for k in K:
                for n in MORE+['base','joint']:
                    mask=np.unpackbits(q[f'{n}_{k}'],count=405,axis=1,bitorder='little').astype(bool)
                    if (n,k) in m:assert np.array_equal(m[n,k],mask)
                    m[n,k]=mask
        px=pixel_map(v,p['ns'],b);mass=px.sum(1)
        ok=(mass>0)&np.stack([((lo<=ns)&(ns<=hi)).any(1)for lo,hi in events[v]]).any(0)
        for k in K:
            for n in METHODS+MORE:
                mask=m[n,k];q=mask.sum(1);t=budgets(p['strength'],k)
                expected=budgets(p['motion'],k)if n in ('change','motionboth') else np.roll(t,len(t)//2)if n=='shift' else t if n in ('temporal','joint','link','broken','semmatched','motmatched') else np.full(len(q),k)
                assert np.array_equal(q,expected)and mask.sum()==k*len(q)
                assert (q>=int(.55*k)).all()and (q<=np.ceil(1.45*k)).all()
                value=float(((px*mask).sum(1)[ok]/mass[ok]).mean())
                if (v,n,k)in orig:assert abs(float(orig[v,n,k]['pixel_coverage'])-value)<1.e-6
                out.append(dict(video=v,method=n,k=k,pixels=value,slots=int(q.sum()),min=int(min(q)),max=int(max(q))))
                tested+=1
    table(OUT/'pixel_check.csv',out)
    assert tested==2800
    summary=[]
    for k in K:
        for n in METHODS+MORE:
            r=[q for q in out if q['k']==k and q['method']==n]
            summary.append(dict(method=n+'_'+str(k),pixels=average(q['pixels']for q in r),min=min(q['min']for q in r),max=max(q['max']for q in r)))
    table(OUT/'pixel_summary.csv',summary)
    print('ALL MASKS OK',tested)
if __name__=='__main__':verify()

