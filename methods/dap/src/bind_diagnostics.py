"""Secondary analyses. None is used to choose the people or the selection hyperparameters."""
from bind_analyze import *
def iou(x,y):
    a,b,c,d=x;e,f,g,h=y
    u=max(0,min(c,g)-max(a,e))*max(0,min(d,h)-max(b,f))
    return u/((c-a)*(d-b)+(g-e)*(h-f)-u)
def calc():
    both=regions();g=both['multi'];audit=[]
    for r in jl(D/'annotations.jsonl'):
        v=r['video']
        for q in g.get(v,{}).get(r['time_group'],[]):
            if q['subject']==r['subject'] and all('O01' in a['boxes_xyxy'] for a in r['frames']):
                for x,y in zip(q['boxes'],r['frames']):
                    audit.append(dict(video=v,frame=y['frame'],subject=q['subject'],iou=iou(x,y['boxes_xyxy']['O01'])))
    table(VIS/'box_agreement.csv',audit)
    def near(v,t,p):
        a=g[v][t]
        z=next(r for r in a if r['subject']==p)
        return max(iou(x,y)for r in a if r!=z for x,y in zip(z['boxes'],r['boxes']))
    rows=[q for q in tab(VIS/'retrieval.csv')if q['panel']=='multi']
    rows+=[q for q in tab(LOCAL/'retrieval.csv')if q['method']=='rgb' and q['panel']=='multi']
    registry=defaultdict(dict)
    for q in rows:
        key=(q['video'],int(q['from_t']),int(q['to_t']),q['subject'])
        registry[key][q['method']]=float(q['top1'])
    assert len(registry)==252
    result=[]
    for key,b in registry.items():
        v,t,u,p=key
        assert len(b)==8
        result.append(dict(video=v,t=t,u=u,subject=p,dt=u-t,overlap=max(near(v,t,p),near(v,u,p)),**b))
    table(VIS/'paired_examples.csv',result)
    contrasts=[]
    for subset,group in [('all',result),('clear',[q for q in result if q['overlap']<.25]),
                         ('occluded',[q for q in result if q['overlap']>=.25])]:
        for m,r in [('joint','pmv'),('deepstack','pmv'),('ds8','pmv'),('ds16','pmv'),('ds24','pmv'),('joint','rgb'),('pmv','rgb')]:
            a,b=[by_video(group,k)for k in [m,r]]
            if not a:continue
            diff=[a[v]-b[v]for v in sorted(a)]
            delta,lo,hi=ci(diff)
            signs=np.array(list(itertools.product([1,-1],repeat=len(diff))))
            obs=np.abs(np.mean(signs*np.array(diff),axis=1))
            p=float(np.mean(obs>=abs(delta)-1e-10))
            contrasts.append(dict(subset=subset,method=m,reference=r,videos=len(a),queries=len(group),
                mean=np.mean(list(a.values())),base=np.mean(list(b.values())),delta=delta,lo=lo,hi=hi,sign_flip_p=p,
                wins=sum(q[m]>q[r]for q in group),losses=sum(q[m]<q[r]for q in group)))
    table(VIS/'paired_video.csv',contrasts)
    z=tab(VIS/'box_coverage.csv')
    edits=tab(VIS/'mask_changes.csv')
    overview=[]
    for k in ['101','202']:
        for m in ['mix75','uniform','norm','semantic',*RULES]:
            p=[q for q in z if q['method']==m and q['k']==k]
            a=[q for q in p if q['active']]
            e=[q for q in edits if q['method']==m and q['k']==k and q['reference']=='mix75']
            n=sum(int(r['changed'])for r in e)
            score=lambda qs,f:np.mean(list(by_video(qs,f).values()))
            overview.append(dict(k=k,method=m,active_rows=len(a),coverage=score(p,'coverage'),active_coverage=score(a,'coverage'),
                upper=score(a,'upper'),lower=score(a,'lower'),slots_vs_mix=n/47 if e else (0 if m=='mix75'else''),
                fraction_vs_mix=n/sum(int(r['total'])*int(k)for r in e) if e else ''))
    table(VIS/'coverage_summary.csv',overview)
    ev=window_events()
    tagged=[r for r in tab(LOCAL/'box_coverage.csv')if r['panel']=='multi' and r['method']=='mix75_202']
    old=[r for r in tab(LOCAL/'multi_actor.csv')if r['method']=='mix75_202']
    omitted=[]
    for r in old:
        v=r['video'];p=r['subject']
        for c in r['truth'].split('|'):
            rows=[x for x in tagged if x['video']==v and x['subject']==p and c in x['active'].split('|')]
            assert rows
            omitted.append(dict(video=v,subject=p,label=c,eligible=len(rows),category_present=int(c in r['prediction'].split('|')),
                assigned=int(c in r['strict_union'].split('|')),box_area=np.mean([float(q['coverage'])for q in rows]),
                upper=np.mean([float(q['upper'])for q in rows]),lower=np.mean([float(q['lower'])for q in rows])))
    table(VIS/'event_retention.csv',omitted)
    print('DIAGNOSTICS',len(result),len(audit),len(omitted))
if __name__=='__main__':calc()
