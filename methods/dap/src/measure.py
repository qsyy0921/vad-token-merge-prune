"""Readout without global thresholds. Metrics are macro over held-out folds.
Each video gets unit weight within each label. Never mix the three probe scales."""
from campus import *
from functools import lru_cache

def binary(rows,field):
    # Descending tied-score groups. Count each source video once per sign.
    ys=np.asarray([r['y']for r in rows])
    if len(set(ys))<2:return ('','','')
    fr=collections.Counter((r['video'],r['y'])for r in rows)
    w=np.array([1/fr[r['video'],r['y']] for r in rows])
    s=np.asarray([r[field]for r in rows])
    idx=np.argsort(-s,kind='stable');end=np.r_[s[idx][1:]!=s[idx][:-1],True]
    tp=np.cumsum((w*ys)[idx])[end];fp=np.cumsum((w*(1-ys))[idx])[end]
    tpr=np.r_[0,tp/tp[-1]];fpr=np.r_[0,fp/fp[-1]]
    auc=float(np.sum((tpr[1:]+tpr[:-1])/2*np.diff(fpr)))
    ap=float((np.diff(tpr)*(tp/(tp+fp))).sum())
    return auc,ap,float(tp[-1]/(tp[-1]+fp[-1]))
def vmean(rows,k):
    by=collections.defaultdict(list)
    for r in rows:by[r['video']].append(r[k])
    return float(np.mean([np.mean(x) for x in by.values()]))
def describe(data,c,fold,setting,g):
    ys=[r for r in data if r['y']];ns=[r for r in data if not r['y']]
    auc,ap,prev=binary(data,'score')
    norm=binary(data,'norm')[0];null=binary(data,'random')[0]
    return dict(grid=g,fold=fold,concept=c,test=setting,npos=len(ys),nneg=len(ns),pos_videos=len({r['video']for r in ys}),
        neg_videos=len({r['video']for r in ns}),auc=auc,ap=ap,prevalence=prev,norm_auc=norm,random_auc=null)
def macro(rows,by,fields):
    groups=collections.defaultdict(list)
    for r in rows:groups[tuple(r[k]for k in by)].append(r)
    ans=[]
    for keys,rs in groups.items():
        x=dict(zip(by,keys))
        x['nfolds']=len(rs)
        for f in fields:
            vals=[r[f]for r in rs if r[f]!='']
            x[f]=float(np.mean(vals)) if vals else ''
        ans.append(x)
    return ans
def stability(d):
    rows=[]
    for h in 'ABC':
        base=OUT/'directions'/h
        for c in d.questions:
            now=np.load(base/(c+'.npz'))
            a=now['w']
            old=ROOT/'outputs'/'directions'/h/(c+'.npz')
            compare=''
            if old.exists() and old!=base/(c+'.npz'):
                ref=np.load(old)['w']
                compare=float(a@ref/(np.linalg.norm(a)*np.linalg.norm(ref)))
            meta=read(base/(c+'.json'));examples=meta['calibration']
            assert all(r['video'] not in {v for v,s in d.group.items()if s==h} for r in examples)
            rows.append(dict(fold=h,concept=c,n=len(examples),cal_videos=meta['n_source_videos'],repeat_cos=compare,
                             calibration_qa_auc=binary([dict(r,score=r['margin'])for r in examples],'score')[0]))
    table(OUT/'fit_diagnostics.csv',rows)
def calc(d,grid):
    g='x'.join(map(str,grid));cs=list(d.questions)
    @lru_cache(400)
    def maps(key):
        v,ns=key
        a=OUT/'maps'/g/f'{v}_{ns[0]:03d}_{ns[1]:03d}.npz'
        with np.load(a) as x:
            assert x['fold']==d.group[v]and list(x['concepts'])==cs and list(x['ns'])==list(ns)
            return x['s'],x['null'],x['norm']
    ex={c:d.examples(c) for c in cs}
    metrics=[];loc=[];raw=[];cases=[];cross=[];corr=[];geom=[]
    for h in 'ABC':
        fs=sorted(set(d.key(k)for k,r in d.rows.items()if r['fold']==h))
        vals=np.concatenate([maps(key)[0] for key in fs])
        words=np.stack([np.load(OUT/'directions'/h/(c+'.npz'))['w'] for c in cs])
        W=words/np.linalg.norm(words,axis=1,keepdims=True)
        sim=W@W.T
        co=np.corrcoef(vals.T)
        for i,p in enumerate(cs):
            for j,q in enumerate(cs):
                if i<j:corr.append(dict(grid=g,fold=h,concept1=p,concept2=q,cosine=sim[i,j],score_r=co[i,j]))
        for b in d.bind:
            if b['fold']!=h:continue
            pk=b['person_id'];ek=b['equipment_source_id'];eq=b['equipment']
            for rel in b['pair_labels']:
                part='P06'if rel=='R06'else'O01'
                if not all((k,c)in d.screen and d.screen[k,c]['label']=='1'for k,c in [(pk,part),(ek,part),(ek,rel)]):continue
                x=maps(d.key(pk))[0];assert d.key(pk)==d.key(ek)
                weights=[overlap(d.boxes(k,part),grid)for k in (ek,pk)]
                for concept in [rel,eq,'O01']:
                    a,z=[pool(x[:,cs.index(concept)],w)for w in weights]
                    cross.append(dict(grid=g,fold=h,id=b['id'],video=b['video'],relation=rel,scorer=concept,focus=part,
                                      true_subject=ek,other_subject=pk,delta=a-z,win=float(a>z)+.5*float(a==z)))
        for c in cs:
            j=cs.index(c)
            rows=[r for r in ex[c] if r['fold']==h]
            out=[];points=[];centroid=[];alld=[]
            for r in rows:
                key=d.key(r['id']);v,ns=key
                a,b,norm=maps(key)
                scores=a[:,j]
                m=overlap(r['boxes'],grid)
                anymask=m>0
                center=overlap(r['boxes'],grid,mode='center')
                assert m.sum()>0
                u=dict(grid=g,fold=h,id=r['id'],video=v,concept=c,kind=r['kind'],y=r['y'],
                        score=pool(scores,m),random=pool(b[:,j],m),norm=pool(norm,m),
                        intersect=pool(scores,anymask),center=pool(scores,center))
                out.append(u)
                if r['y']==0:continue
                k=max(1,round(.05*len(scores)))
                top=np.argpartition(-scores,k-1)[:k]
                pr=anymask[top].mean()
                def hit(v):return float(anymask[np.argmax(v)])
                pos=np.maximum(scores-scores.mean(),0)
                pts=dict(video=v,point=hit(scores),chance=float(anymask.mean()),norm_point=hit(norm),random_point=hit(b[:,j]),
                      coverage5=float(m[top].sum()/m.sum()),precision5=float(pr),energy=float(pos[anymask].sum()/max(pos.sum(),1e-12)),
                      miss_center=float(center.sum()==0),hit5=float(anymask[top].any()),n_cells=float(anymask.sum()))
                points.append(pts)
                if v in ['08_0077','08_0080']or r['id']in ['001','076','156','205']:
                    cases.append(dict(grid=g,id=r['id'],video=v,concept=c,frame_1=ns[0],frame_2=ns[1],score=u['score'],**{z:y for z,y in pts.items()if z!='video'}))
            raw+=out
            # Same-object contrasts often have only one independent source; never pool them into the easy set.
            main=[r for r in out if r['kind']!='same_object_negative']
            if main:
                metrics.append(describe(main,c,h,'easy' if c[0]=='R' else 'standard',g))
            if c.startswith('R'):
                hard=[r for r in out if r['kind']!='easy_no_equipment']
                if any(r['y']==0 for r in hard):metrics.append(describe(hard,c,h,'same_object_descriptive',g))
            if points:
                loc.append(dict(grid=g,fold=h,concept=c,n=len(points),videos=len(set(p['video']for p in points)),
                                **{t:vmean(points,t)for t in points[0]if t!='video'}))
                geom.append(dict(grid=g,fold=h,concept=c,n=len(points),miss_center=sum(p['miss_center']for p in points),
                                 center_auc=binary([r for r in main if r['center'] is not None],'center')[0],
                                 intersect_auc=binary(main,'intersect')[0],area_auc=binary(main,'score')[0]))
    for name,r in [('by_fold',metrics),('localization',loc),('readouts',raw),('binding',cross),('similarity',corr),('geometry',geom),('cases',cases)]:
        table(OUT/'scores'/f'{g}_{name}.csv',r)
    # Same target and same box for both directions, across matched on/off states.
    natural=[]
    for eq,rel,on,off in [('O02','R01',['219'],['N010','N011']),('O03','R05',['227','N001'],['N003','N004']),('O03','R06',['227','N001'],['N004'])]:
        for c in [eq,rel]:
            for k in on+off:
                assert d.rows[k]['fold']=='B'
                x=maps(d.key(k))[0][:,cs.index(c)]
                w=overlap(d.boxes(k,rel),grid)
                natural.append(dict(grid=g,fold='B',video=d.rows[k]['video'],id=k,relation=rel,scorer=c,state=int(k in on),
                                    score=pool(x,w),rank_percentile=float((x<pool(x,w)).mean())))
    table(OUT/'scores'/f'{g}_natural.csv',natural)
    return metrics,loc,cross
def main():
    d=Campus();stability(d)
    allm=[];alll=[];allc=[]
    for grid in CFG['resolutions']:
        m,l,c=calc(d,grid);allm+=m;alll+=l;allc+=c
        print('MEASURE',grid,len(m),len(c))
    m=macro(allm,['grid','concept','test'],['auc','ap','prevalence','norm_auc','random_auc'])
    l=macro(alll,['grid','concept'],['point','chance','norm_point','random_point','coverage5','precision5','energy','miss_center','hit5','n_cells'])
    table(OUT/'readability.csv',m);table(OUT/'localization.csv',l)
    for x in m:
        if x['concept']in CFG['pilot']and x['grid']=='27x15': print(x)
    print('MEASURE COMPLETE')
if __name__=='__main__':main()
