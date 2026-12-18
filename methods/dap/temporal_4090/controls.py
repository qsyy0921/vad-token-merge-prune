"""Supplementary, post-hoc spatial controls. No model outputs are generated here."""
from diagnostics import *
from policy import prior_maps,focus,neighbor
def run():
    fold,_=cohort()
    B=weights_x().astype('f')
    rows=[];comparison=[]
    for i,v in enumerate(sorted(fold)):
        p,m=load(v)
        with np.load(OUT/'maps'/f'{v}.npz')as a:
            _,_,_,fuse,delta=prior_maps(a['s'],a['ids'],a['change'])
            rank=lambda x:np.argsort(np.argsort(x,axis=1,kind='stable'),axis=1,kind='stable')
            order=.75*np.sort(rank(a['base']),axis=2)[:,:,-3:].mean(2)+.25*rank(a['norm'])
        full=focus(fuse)
        assert np.allclose(full,p['local'])
        maps={'semantic':focus((fuse-.25*delta[:,:,None])/.75),'motion':.7*delta+.3*neighbor(delta),
              'shifted':np.roll(full.reshape(-1,15,27),13,axis=2).reshape(-1,405),'both':full}
        ranks={name:np.argsort(-x,axis=1,kind='stable') for name,x in maps.items()}
        px=pixel_map(v,p['ns'],B)
        mass=px.sum(1)
        ref=[(int(q['start']),int(q['end']))for q in tab(ROOT/'data/binding_events.csv')if q['video']==v]
        frames0=p['ns'].reshape(-1,2)
        ok=(mass>0)&np.stack([((a<=frames0)&(frames0<=b)).any(1)for a,b in ref]).any(0)
        assert ok.any()
        for k in K:
            for name,ranks0 in ranks.items():
                out=np.zeros_like(m['base',k])
                cap=round(.25*k)
                for t,old in enumerate(m['base',k]):
                    out[t,ranks0[t,:cap]]=True
                    pool=np.flatnonzero(old&~out[t])
                    out[t,pool[np.argsort(-order[t,pool],kind='stable')[:k-cap]]]=True
                assert np.all(out.sum(1)==k)
                if name=='both':assert np.array_equal(out,m['local',k])
                rows.append(dict(video=v,k=k,method=name,scope='dev7' if v in DEV else 'other93',
                    pixels=float(((px*out).sum(1)[ok]/mass[ok]).mean()),exchange=float((out&~m['base',k]).sum()/out.sum())))
        if (i+1)%25==0:print('SPATIAL',i+1,flush=True)
    table(A/'spatial_control.csv',rows)
    val=tab(A/'video_mask.csv')
    for k in K:
        s={q:{r['video']:r['pixels']for r in rows if r['k']==k and r['method']==q}for q in maps}
        for q in METHODS:
            s[q]={r['video']:float(r['pixel_coverage'])for r in val if int(r['k'])==k and r['method']==q}
        for scope,vs in [('all',sorted(fold)),('other93',sorted(set(fold)-set(DEV)))]:
            for first,second in [('semantic','motion'),('both','motion'),('both','shifted'),('temporal','change'),('temporal','shift'),('joint','base'),('link','joint'),('link','broken')]:
                d=[s[first][v]-s[second][v]for v in vs]
                diff,l,h=ci(d)
                comparison.append(dict(scope=scope,n=len(vs),budget=k,first=first,second=second,first_value=average(s[first][v]for v in vs),
                  second_value=average(s[second][v]for v in vs),delta=diff,lo=l,hi=h,wins=sum(x>0 for x in d),losses=sum(x<0 for x in d)))
    table(A/'pixel_paired.csv',comparison)
    print('POSTHOC DONE')
if __name__=='__main__':run()

