"""Run after all masks are frozen. This is the only phase that sees test identities and action times."""
from pathlib import Path
import numpy as np,sys,csv,json,collections
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from campus import jl,read,table,dump
from layers import assignment
R=ROOT/'outputs/running3'; D=ROOT/'data'; O=R/'diagnostics'
O.mkdir(exist_ok=True,parents=True)
def tab(path):
    with path.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def mean(x):
    z=list(x);return float(np.mean(z)) if z else None
def auc(y,s):
    y=np.array(y,bool);x=np.array(s,float)
    if not y.any() or y.all():return None
    d=x[y,None]-x[None,~y];return float(np.mean((d>0)+.5*(d==0)))
def sign(z):return float(z>1.e-7)+.5*float(abs(z)<=1.e-7)
def rect(box):
    x,y,r,b=np.array(box)*[27/856,15/480,27/856,15/480]
    a=np.arange(27);u=np.arange(15)
    w=np.maximum(0,np.minimum(r,a+1)-np.maximum(x,a))
    h=np.maximum(0,np.minimum(b,u+1)-np.maximum(y,u))
    z=np.outer(h,w).ravel();return z/z.sum()
def pool(boxes):return np.mean([rect(x)for x in boxes],0)
def vmean(rows,key):
    g=collections.defaultdict(list)
    for row in rows:g[row['video']].append(row[key])
    return mean(mean(v)for v in g.values())
def equal(boxes,other):
    wh=np.minimum(boxes[:,2:]-boxes[:,:2],other[:,2:]-other[:,:2])
    def around(b):
        c=(b[:,2:]+b[:,:2])/2
        return np.hstack([c-wh/2,c+wh/2])
    return around(boxes),around(other)
def static(v,fold,sc,ann,raw,old,queries,ids,samples):
    for i,boxes in sc.items():
        q=ann[i]
        if q['video']!=v:continue
        t=q['time_group']
        assert q['fold']==fold
        for name,concept,alt in [('torso','P02','P05'),('leg','P05','P02'),('foot','P06','P05'),('lean','S02',None),('wide','S07',None),('split','S07',None)]:
            if concept not in boxes or (alt and alt not in boxes):continue
            if alt:
                a,b=equal(boxes[concept][1],boxes[alt][1]);w=pool(a)-pool(b)
            else:w=pool(boxes[concept][1])
            val=raw[:,t,:,queries.index(name)]@w
            assert val.shape==(4,)
            orig=old[t,:,ids.index(concept)]@w
            samples.append(dict(video=v,id=i,subject=q['subject'],fold=fold,query=name,ref=concept,control=alt or 'pose',label=boxes[concept][0],
                legacy=orig,pmv=val[0],ds8=val[1],ds16=val[2],ds24=val[3],mixed=np.array([.45,.23,.24,.08])@val))
def static_summary(samples):
    stats=[]
    for name in sorted(set(z['query']for z in samples)):
        qs=[z for z in samples if z['query']==name]
        for stream in ('legacy','pmv','ds8','ds16','ds24','mixed'):
            values=[]
            for h in 'ABC':
                g=[z for z in qs if z['fold']==h]
                if g[0]['control']=='pose':s=auc([z['label'] for z in g],[z[stream]for z in g])
                else:s=vmean([dict(video=z['video'],hit=sign(z[stream]))for z in g],'hit')
                values.append(s)
            stats.append(dict(query=name,vs=qs[0]['control'],metric='AUC'if qs[0]['control']=='pose'else 'matched_win',n=len(qs),videos=len(set(z['video']for z in qs)),stream=stream,
                    fold_A=values[0],fold_B=values[1],fold_C=values[2],macro=mean(x for x in values if x is not None)))
    table(O/'static_summary.csv',stats)
def iou(p,g):
    x,y,w,h=p['x'],p['y'],p['w'],p['h']
    l,u,r,b=np.mean(g['boxes'],0)*[27/856,15/480,27/856,15/480]
    a=max(0,min(x+w*.5,r)-max(x-w*.5,l))*max(0,min(y+h*.5,b)-max(y-h*.5,u))
    return a/(w*h+(r-l)*(b-u)-a+1.e-8)
def track_eval(v,states,ref,metrics,detail):
    if not ref:return
    for bound in (.1,.3,.5):
        outputs={};assignments={};candidates=0;hits=0;total=0;best=[]
        for t,rows in sorted(ref.items()):
            pred=[q for q in states if q['t']==t];candidates+=len(pred)
            mat=np.array([[iou(p,g) for p in pred]for g in rows]).reshape(len(rows),len(pred))
            best+=list(mat.max(1) if len(pred)else np.zeros(len(rows)))
            pairs=assignment(np.where(mat>=bound,1+mat,-1.))
            total+=len(rows);hits+=len(pairs)
            outputs[t]={q['subject']for q in rows}
            assignments[t]={rows[i]['subject']:pred[j]for i,j in pairs}
            for i,q in enumerate(rows):
                p=assignments[t].get(q['subject'])
                detail.append(dict(video=v,t=t,subject=q['subject'],min_iou=bound,best_iou=float(np.max(mat[i],initial=0.)),track=p['track'] if p else -1,
                                  spatial=p['spatial_id'] if p else -1))
        for column in ['track','spatial_id']:
            same=possible=eligible=wrong=predlinks=0
            for t,actors in outputs.items():
                if t+1 not in outputs:continue
                s1,s2=assignments[t],assignments[t+1]
                for who in actors&outputs[t+1]:
                    eligible+=1
                    if who in s1 and who in s2:
                        possible+=1;same+=int(s1[who][column]==s2[who][column])
                for p,x in s1.items():
                    for a,y in s2.items():
                        if x[column]==y[column]:wrong+=int(p!=a);predlinks+=1
            metrics.append(dict(video=v,method=column,min_iou=bound,labels=total,candidates=candidates,detected=hits,mean_best_iou=mean(best),
                                 adjacent_gt=eligible,both_detected=possible,links=predlinks,same=same,swaps=wrong))
def tracks_summary(track):
    out=[]
    for threshold in (.1,.3,.5):
        for col in ['track','spatial_id']:
            z=[x for x in track if x['method']==col and x['min_iou']==threshold]
            agg={k:sum(row[k]for row in z)for k in ['labels','candidates','detected','adjacent_gt','both_detected','links','same','swaps']}
            out.append(dict(method=col,min_iou=threshold,videos=len(z),**agg,coverage=agg['detected']/agg['labels'],
                 conditional=agg['same']/max(1,agg['both_detected']),end_to_end=agg['same']/max(1,agg['adjacent_gt']),
                 link_f1=2*agg['same']/max(1,agg['adjacent_gt']+agg['links'])))
    table(O/'track_summary.csv',out)
def main():
    assert read(R/'selection.json')['legacy_equal']
    ref=read(ROOT/'outputs/main/whole/reference.json')
    ann={q['id']:q for q in jl(D/'annotations.jsonl')}
    sc=collections.defaultdict(dict)
    for q in tab(D/'screened.csv'):
        if q['concept'] in ('P02','P05','P06','O01','S07','S02') and q['label'] in ('0','1'):
            sc[q['id']][q['concept']]=(int(q['label']),np.array([json.loads(q['frame1_xyxy']),json.loads(q['frame2_xyxy'])],float))
    ev=tab(D/'binding_events.csv')
    dense=collections.defaultdict(lambda:collections.defaultdict(list))
    for q in jl(D/'binding_pairs.jsonl'):dense[q['video']][q['time_group']].append(q)
    track=[];matches=[];parts=[];time_clips=[];scores=[];probe=[]
    for n,v in enumerate(sorted(v for v,z in ref.items()if z['usable']),1):
        with np.load(R/'plans'/f'{v}.npz')as p:
            traces=dict(p)
        ns=traces['ns'].reshape(-1,2)
        with np.load(R/'features'/f'{v}.npz')as f,np.load(ROOT/'outputs/temporal_4090/maps'/f'{v}.npz')as a:
            static(v,ref[v]['fold'],sc,ann,f['raw'],a['s'],list(f['queries']),list(a['ids']),probe)
        states=read(R/'tracks'/f'{v}.json')
        track_eval(v,states,dense[v],track,matches)
        active=np.zeros(len(ns),bool)
        for q in ev:
            if q['video']==v and q['label']=='running':
                active|=np.any((ns>=int(q['start']))&(ns<=int(q['end'])),axis=1)
        assert bool(active.any())==('running'in ref[v]['labels'])
        with np.load(ROOT/'outputs/temporal_4090/plans'/f'{v}.npz')as prev:
            signals=dict(static=traces['static_score'],motion=traces['motion_score'],event=traces['event_score'],legacy_run=prev['semantic'][:,1],legacy_motion=prev['motion'])
            prevm={f'joint_{k}':prev[f'joint_{k}']for k in (101,202)}
        for m,s in signals.items():
            score=float(np.sort(s)[-min(3,len(s)):].mean())
            scores.append(dict(video=v,method=m,running=int(active.any()),score=score,within=auc(active,s),T=len(ns),active=int(active.sum())))
        for token,z in {**traces,**prevm}.items():
            if not token.endswith(('_101','_202')):continue
            method,k=token.rsplit('_',1);k=int(k)
            mask=np.unpackbits(z,axis=1,count=405,bitorder='little')
            assert mask.sum()==k*len(ns)
            if not active.any():continue
            quota=mask.sum(1)
            time_clips.append(dict(video=v,method=method,budget=k,active_share=float(active.mean()),relative_quota=float(quota[active].mean()/k)))
            for i,boxes in sc.items():
                q=ann[i]
                if q['video']!=v or q['source_action']!='running':continue
                t=q['time_group'];assert ns[t].tolist()==[x['frame']for x in q['frames']]
                for c in ('O01','P02','P05','P06'):
                    if c not in boxes:continue
                    wx=[float(rect(b)@mask[t]) for b in boxes[c][1]]
                    parts.append(dict(video=v,subject=q['subject'],id=i,t=t,method=method,budget=k,concept=c,coverage=mean(wx),both=int(min(wx)>=.5-1e-7)))
        if n%25==0:print('DIAG',n,flush=True)
    for name,z in [('track_videos',track),('track_hits',matches),('times',scores),('allocation',time_clips),('coverage',parts),('probes',probe)]:
        table(O/(name+'.csv'),z)
    static_summary(probe);tracks_summary(track)
    summary=[]
    for name in signals:
        z=[q for q in scores if q['method']==name]
        y=[q for q in z if q['within'] is not None]
        summary.append(dict(method=name,n=len(y),within=mean(q['within']for q in y),clip_auc=auc([q['running']for q in z],[q['score']for q in z])))
    table(O/'time_summary.csv',summary)
    pooled=[]
    for k in [101,202]:
        for m in ['semantic','static','track','motion','joint','eventflat','shift','event']:
            z=[q for q in time_clips if q['budget']==k and q['method']==m]
            row=dict(budget=k,method=m,n=len(z),quota=mean(q['relative_quota'] for q in z))
            for c in ('O01','P02','P05','P06'):
                zz=[q for q in parts if q['budget']==k and q['method']==m and q['concept']==c]
                row[c]=vmean(zz,'coverage');row[c+'_both']=vmean(zz,'both')
            # Require at least half the area in each frame of a pair for torso and legs.
            who=collections.defaultdict(dict)
            for q in parts:
                if q['budget']==k and q['method']==m:who[q['video'],q['subject'],q['t']][q['concept']]=q['both']
            allpairs=[(v,i,t,d['P02']*d['P05'])for (v,i,t),d in who.items()if 'P02'in d and 'P05'in d]
            row['body_pair_n']=len(allpairs)
            row['body_pair']=mean(ok for v,i,t,ok in allpairs)
            valid={(v,i,t):ok for v,i,t,ok in allpairs}
            linked=[ok*valid[v,i,t+1] for v,i,t,ok in allpairs if (v,i,t+1)in valid]
            row['continuity_n']=len(linked);row['continuity']=mean(linked)
            pooled.append(row)
    table(O/'coverage_summary.csv',pooled)
    print('COMPLETE',len(scores),len(parts),flush=True)
if __name__=='__main__':main()
