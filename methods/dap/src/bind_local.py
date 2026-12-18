"""Local checks and baselines on existing V5 selection indices. No feature vectors are inferred."""
from bind_core import *
from PIL import Image
from pathlib import Path
import argparse,csv
import study_score as st
def tab(f):
    with f.open(encoding='utf-8-sig')as inp:return list(csv.DictReader(inp))
def windows(root,ref):
    x=[];tracks=defaultdict(list)
    for v,a in ref.items():
        if not a['usable']:continue
        src=read(root/'annotations'/(v+'.json'))
        for o in src['异常对象']:
            p=o['对象ID']
            for act in o['动作记录']:
                y=act['类别'];lo,hi=act['事件帧区间']
                assert lo<=hi and y in a['actors'][p]['labels']
                tracks[v,p].append((lo,hi,y))
                x.append(dict(video=v,subject=p,label=y,start=lo,end=hi,event=act['事件ID']))
    assert len(tracks)==145 and len(x)==172
    for (v,p),arr in tracks.items():assert {t[-1]for t in arr}==set(ref[v]['actors'][p]['labels'])
    table(D/'binding_events.csv',x)
    return tracks
def weighted_rgb(images,boxes):
    # Handcrafted negative control only. Histogram of each crop, averaged over two frames.
    both=[]
    for img,b in zip(images,boxes):
        x,y,u,t=b
        hist=[]
        for a,z in [(0.,1.),(.12,.54),(.54,.94)]:
            k=img[int(y+(t-y)*a):int(y+(t-y)*z),int(x):int(u)].astype(int)//32
            h=np.bincount((k[:,:,0]*64+k[:,:,1]*8+k[:,:,2]).ravel(),minlength=512)
            hist.append(np.sqrt(h/h.sum()))
        both.append(hist)
    return normalized(np.mean(both,axis=0))[None]
def rgb_test(root,d):
    ret=[];imhash={}
    for panel,g in d.items():
        for v,ts in g.items():
            feat={}
            for t,rr in ts.items():
                ims=[]
                for n in rr[0]['frames']:
                    p=root/'frames'/v/f'{n:03d}.jpg'
                    with Image.open(p)as im:ims.append(np.asarray(im.convert('RGB')))
                    if panel=='multi':imhash[f'{v}/{n:03d}.jpg']=hashlib.sha256(p.read_bytes()).hexdigest()
                for r in rr:feat[r['id']]=weighted_rgb(ims,r['boxes'])
            ret+=retrieval(panel,v,ts,feat,{'rgb':[0]})
    dump(D/'binding_sha.json',imhash)
    return aggregate_id(ret,LOCAL)
def weights_x():
    b=np.arange(857)/856*27
    return np.maximum(0,np.minimum(np.arange(27)[:,None]+1,b[1:])-np.maximum(np.arange(27)[:,None],b[:-1]))*(856/27)
def pixel_weights(m,B):
    # Integral of binary annotation in each PMV cell, exact horizontal area and 32 rows/cell.
    y=np.asarray(m,dtype=np.uint8).reshape(15,32,856).sum(1)
    w=(y@B.T).ravel()
    assert np.isclose(w.sum(),y.sum())
    return w
def identity_diagnosis(ref,z,actors,methods):
    detail=[];rec=[]
    for m in methods:
        for v in MULTI:
            vids=z[v,m];pred=set(vids['pred_labels'].split('|'))-{''}
            for p,x in ref[v]['actors'].items():
                y=set(x['labels'])
                if len(y)<2:continue
                same=[set(s['labels'].split('|'))for s in actors[v,m]if s['match']==p]
                recovered=set().union(*same)
                q='complete' if y in same else 'invalid' if not int(vids['valid'])else (
                 'missing_class' if y-pred else 'split' if recovered==y else 'unbound_or_extra')
                detail.append(dict(method=m,video=v,subject=p,truth='|'.join(sorted(y)),prediction=vids['pred_labels'],
                     strict_union='|'.join(sorted(recovered)),class_absent='|'.join(sorted(y-pred)),category=q))
        count=Counter(r['category'] for r in detail if r['method']==m)
        a=[r for r in z.values()if r['method']==m]
        def total(f):return sum(int(r[f])for r in a)
        lack=sum(1 for v,r in ref.items()if r['usable'] for x in r['actors'].values()
                       for k in x['labels'] if k not in z[v,m]['pred_labels'].split('|'))
        rec.append(dict(method=m,strict_hits=total('actor_strict'),missing_class=lack,
                 insufficient_number=total('actor_gt')-total('count_tp')-lack,
                 identity_gap=total('count_tp')-total('actor_strict'),
                 ambiguous=total('actor_inclusive')-total('actor_strict'),
                 **{'multi_'+k:count[k]for k in ['complete','missing_class','split','unbound_or_extra','invalid']}))
    table(LOCAL/'attribution.csv',rec)
    table(LOCAL/'multi_actor.csv',detail)
def run(root):
    LOCAL.mkdir(exist_ok=True,parents=True)
    whole=ROOT/'results'/'whole';nxt=ROOT/'results'/'next'
    summary=nxt/'4_expand'
    data=regions();ref=read(whole/'reference.json')
    tracks=windows(root,ref)
    methods=[q['method']for q in tab(summary/'summary.csv') if q['subset']=='all']
    z={(r['video'],r['method']):r for r in tab(summary/'per_video.csv')}
    actors=defaultdict(list)
    for r in tab(summary/'actors.csv'):actors[r['video'],r['method']].append(r)
    identity_diagnosis(ref,z,actors,methods)
    for row in rgb_test(root,data):print(row['panel'],row['scope'],row['method'],row['queries'],round(row['top1'],3))
    B=weights_x()
    boxes=[];px=[];case=[];nc=0
    for iv,v in enumerate(sorted(v for v,s in ref.items()if s['usable'])):
        frames=read(whole/'videos'/v/'full.json')['frame_indices']
        times=len(frames)//2
        masks=np.ones((len(methods),times,405),bool)
        for j,m in enumerate(methods):
            if m=='full':continue
            p=st.policy_file(whole,nxt,v,m)
            assert frames==read(p)['frame_indices']
            arr=np.load(p.with_name(p.stem+'_indices.npy'))
            masks[j]=False;masks[j].reshape(-1)[arr]=True
            assert np.all(masks[j].sum(1)==int(m.split('_')[-1]))
        for panel,g in data.items():
            for t,rr in g.get(v,{}).items():
                for r in rr:
                    assert r['frames']==frames[2*t:2*t+2]
                    if panel=='multi':nc+=1
                    p=r['subject'];active=sorted(set(y for l,u,y in tracks.get((v,p),[]) if any(l<=f<=u for f in r['frames'])))
                    m=masks[:,t];w=bands(r['boxes']);vals=m@w.T
                    for j,method in enumerate(methods):
                        a,b,c=vals[j];boxes.append(dict(panel=panel,video=v,subject=p,t=t,active='|'.join(active),
                            method=method,coverage=float(a),upper=float(b),lower=float(c),empty=int(a==0)))
        # Ground truth is never used to recompute a selection.
        mm=np.load(root/'annotations/reviewed_11/test_pixel_mask'/f'{v}.npy',mmap_mode='r')
        hits=[]
        for t in range(times):
            w=sum(pixel_weights(mm[n],B)for n in frames[2*t:2*t+2])
            if w.sum()==0:continue
            hits.append(masks[:,t]@(w/w.sum()))
        if hits:
            h=np.asarray(hits)
            for j,m in enumerate(methods):
                px.append(dict(video=v,method=m,pairs=len(hits),coverage=np.mean(h[:,j]),zero=np.mean(h[:,j]==0),
                    class_exact=z[v,m]['exact'],strict_hits=z[v,m]['actor_strict']))
        del mm
        if iv%20==19:print('coverage',iv+1,flush=True)
    assert nc==108
    table(LOCAL/'box_coverage.csv',boxes)
    table(LOCAL/'mask_coverage.csv',px)
    for m in methods:
        pp=[q for q in px if q['method']==m]
        r=dict(method=m,videos=len(pp),pairs=sum(a['pairs']for a in pp),pixel_macro=np.mean([a['coverage']for a in pp]))
        for panel in ['main','multi','multi_active']:
            b=[a for a in boxes if a['method']==m and (a['panel']==panel if panel!='multi_active'
                else a['panel']=='multi' and a['active'])]
            for key in ['coverage','upper','lower','empty']:r[panel+'_'+key]=np.mean(list(by_video(b,key).values()))
        case.append(r)
    table(LOCAL/'coverage_summary.csv',case)
    table(LOCAL/'new_pairs.csv',[dict(video=v,subject=r['subject'],group=t,frame1=r['frames'][0],frame2=r['frames'][1],
         box1=r['boxes'][0],box2=r['boxes'][1])for v,g in data['multi'].items()for t,rr in g.items()for r in rr])
    print('LOCAL DONE',len(px),len(boxes),len(case))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--test-root',type=Path,required=True)
    run(p.parse_args().test_root)
