"""Post-hoc audit of the existing campus PMV study. Read-only inputs, no training or remote model."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from collections import defaultdict, Counter
import sys,csv,json,argparse
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
from campus import overlap
from whole_coverage import rectangle
data=ROOT/'data';r=ROOT/'results';t=r/'temporal_4090';b=r/'binding/gpu'
dest=r/'running_diagnosis'
def read(p):return json.loads(p.read_bytes())
def tab(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def save(name,q):
    with (dest/(name+'.csv')).open('w',newline='',encoding='utf-8-sig')as f:
        out=csv.DictWriter(f,fieldnames=list(q[0]));out.writeheader();out.writerows(q)
def mean_by_video(records,k):
    groups=defaultdict(list)
    for q in records:groups[q['video']].append(q[k])
    return np.mean([np.mean(v)for v in groups.values()])
ann={a['id']:a for a in map(json.loads,(data/'annotations.jsonl').read_text(encoding='utf-8-sig').splitlines())}
pos=defaultdict(dict)
for q in tab(data/'screened.csv'):
    if q['label']=='1':pos[q['id']][q['concept']]=np.array([json.loads(q['frame1_xyxy']),json.loads(q['frame2_xyxy'])],float)
def pool(boxes):
    return np.mean([rectangle(x) for x in boxes],axis=0)
def sign(x):return float(x>1e-7)+.5*float(abs(x)<=1e-7)
def detail():
    geometry=[];coverage=[];matches=[];video_rows=[]
    cases=['01_0026','03_0033','05_0023','07_0049']
    for i,a in ann.items():
        v=a['video'];action=a.get('source_action')or 'extra'
        for c in ['P02','P05','P06']:
            if c not in pos[i]:continue
            w=pos[i][c]
            for j,(l,u,x,y) in enumerate(w):
                f=a['frames'][j]['frame'];area=(x-l)*(y-u)*405/(856*480)
                row=dict(id=i,subject=a['subject'],video=v,source=action,frame=f,concept=c,width=x-l,height=y-u,area_in_cells=area)
                geometry.append(row)
    for v in cases:
        idx=tab(t/'diagnostics/temporal_labels.csv')
        q=next(x for x in idx if x['video']==v and x['label']=='running')
        with np.load(t/f'plans/{v}.npz')as p,np.load(t/f'supplement/plans/{v}.npz')as ext:
            preds=[];ns=p['ns'].reshape(-1,2)
            for store,info in [(t,p),(t/'supplement',ext)]:
                for path in sorted((store/'videos'/v).glob('*.json')):
                    if store!=t and path.stem.split('_')[0]in ['base','joint']:continue
                    z=read(path);o=z['parsed'] or {};labels=o.get('异常类别',[])
                    assert z['frame_indices']==p['ns'].tolist()
                    mask=np.unpackbits(info[path.stem],axis=1,count=405,bitorder='little')
                    cite=any('跑' in q['异常具体描述'] for q in o.get('异常对象',[]))
                    preds.append((z['parsed'] is not None,'running'in labels,cite))
                    for a0 in geometry:
                        if a0['video']!=v or a0['source']!='running':continue
                        i=a0['id'];g=ann[i]['time_group'];c=a0['concept'];j=list(ns[g]).index(a0['frame'])
                        fraction=mask[g]@rectangle(pos[i][c][j])
                        coverage.append(dict(**a0,method=path.stem,frame_group=g,visible=float(fraction),running=int('running' in labels),text_run=int(cite)))
            assert len(preds)==28
            labels=read(b/f'videos/{v}/full_405.json')['parsed']['异常类别']
            meta=dict(video=v,full_405='|'.join(labels),conditions=len(preds),valid=sum(i[0]for i in preds),running=sum(i[1]for i in preds),
                      text_run=sum(i[2]for i in preds),auc=q['cue'],active_pairs=q['n'],pairs=q['T'])
            for c in ['P02','P05','P06']:
                x=[u['visible']for u in coverage if u['video']==v and u['concept']==c and u['method']=='joint_202']
                meta[c+'_n']=len(x);meta[c+'_covered']=np.mean(x)
            video_rows.append(meta)
    for grid in ['27x15','36x20','54x30']:
        scores=tab(r/f'scores/{grid}_readouts.csv')
        for c in ['P05','P06']:
            mapping={(x['id'],x['kind']):float(x['score'])for x in scores if x['concept']==c}
            for i,a in ann.items():
                if (i,'positive') not in mapping or (i,'other_part')not in mapping:continue
                p,n=mapping[i,'positive'],mapping[i,'other_part']
                matches.append(dict(grid=grid,concept=c,id=i,video=a['video'],source=a.get('source_action')or 'extra',target=p,torso=n,win=sign(p-n)))
    stats=[]
    for scope in ['all','running']:
        for c in ['P05','P06']:
            bx=[a for a in geometry if a['concept']==c and (scope=='all'or scope==a['source'])]
            for g in ['27x15','36x20','54x30']:
                area=np.array([a['area_in_cells'] for a in bx])*int(g.split('x')[0])**2/27**2
                zz=[a for a in matches if a['grid']==g and a['concept']==c and(scope=='all'or scope==a['source'])]
                stats.append(dict(sample=scope,grid=g,concept=c,n_boxes=len(bx),median_area_cells=np.median(area),smaller_than_cell=np.mean(area<1),contrasts=len(zz),videos=len(set(u['video']for u in zz)),pair_win=np.mean([u['win']for u in zz]),video_win=mean_by_video(zz,'win')))
    for name,q in [('geometry',geometry),('part_coverage',coverage),('four_clips',video_rows),('part_vs_torso',matches),('part_summary',stats)]:save(name,q)
    print('videos',[(a['video'],a['running'],a['valid'],round(a['P06_covered'],4)) for a in video_rows])
    print('running',[(x['concept'],x['grid'],x['videos'],x['contrasts'],round(x['video_win'],3))for x in stats if x['sample']=='running'])
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def overlap_any(x,y):
    return np.any((x[:,2]>y[:,0])&(x[:,0]<y[:,2])&(x[:,3]>y[:,1])&(x[:,1]<y[:,3]))
def nearby(boxes,ctrl,all_people):
    for k in [3,-3,4,-4,5,-5]:
        delta=np.array([k,0,k,0])*856/27
        if all(a[:,0].min()>=0 and a[:,2].max()<=856 and not any(overlap_any(a,y)for y in all_people) for a in (boxes+delta,ctrl+delta)):
            return delta
def same_size(x,y):
    sz=np.minimum(x[:,2:]-x[:,:2],y[:,2:]-y[:,:2])
    def match(b):
        ctr=.5*(b[:,2:]+b[:,:2])
        return np.hstack((ctr-sz/2,ctr+sz/2))
    return match(x),match(y)
def cached(cache):
    groups=defaultdict(list);known=defaultdict(list)
    for i,a in ann.items():
        key=a['video'],a['time_group']
        if all(c in pos[i]for c in ('P02','P05','P06')):groups[key].append(i)
        if 'O01'in pos[i]:known[key].append(pos[i]['O01'])
    for z in map(json.loads,(data/'binding_pairs.jsonl').read_text('utf-8-sig').splitlines()):known[z['video'],z['time_group']].append(np.array(z['boxes']))
    meta=read(cache/'metadata.json')
    assert meta['streams']==['pmv','ds8','ds16','ds24'] and meta['grid']==[27,15]
    frozen={h:dict(np.load(r/f'weights/fold_{h}.npz'))for h in 'ABC'}
    rows=[];descs=[];layers=meta['streams'];summary=[];details=[]
    for (v,k),ids in sorted(groups.items()):
        file=cache/f'{v}_{k:03d}.npy'
        if not file.exists():continue
        x=np.load(file).astype('f')
        assert x.shape==(4,405,4096)
        x=x-x.mean(1,keepdims=True)
        full=read(r/f'whole/videos/{v}/full.json')['frame_indices']
        for i in ids:
            a=ann[i]
            assert [q['frame']for q in a['frames']]==full[2*k:2*k+2]
            for c,h in [('P06','P05'),('P06','P02'),('P05','P02')]:
                lo,hi=same_size(pos[i][c],pos[i][h])
                delta=nearby(lo,hi,known[v,k])
                if delta is None:continue
                w=np.stack([pool(y) for y in (lo,hi,lo+delta,hi+delta)]).astype('f')
                loc=unit(w@x)
                # The sign of (a-b)·(c-d) compares identity vs swapped assignment for unit features.
                df=loc[:,0]-loc[:,1]
                dc=loc[:,2]-loc[:,3]
                diff=np.stack([df,dc,df-dc],axis=0)
                proj=frozen[a['fold']]
                j=list(proj['concepts']).index(c)
                score=x[0]@proj['W'][j]
                dap=float((w[0]-w[1])@score)
                dap_shift=float((w[2]-w[3])@score)
                descs.append(unit(diff))
                rows.append(dict(id=i,video=v,scene=v[:2],time=k,contrast=c+'_'+h,source=a.get('source_action')or 'extra',
                    dap_win=sign(dap),dap_difference=dap,dap_shift_difference=dap_shift,
                    shift=int(np.rint(delta[0]*27/856)),overlap=np.minimum(w[0],w[1]).sum()))
    X=np.stack(descs)
    for scope in ['all','running']:
        for name in ['P06_P05','P06_P02','P05_P02']:
            ii=[i for i,q in enumerate(rows)if q['contrast']==name and (scope=='all'or q['source']==scope)]
            cells=[rows[i]for i in ii]
            videos=np.array([q['video']for q in cells])
            view=np.array([q['scene']for q in cells])
            valid=np.array([q['scene'] for q in cells])[:,None]!=view[None,:]
            idx=np.triu(valid,k=1)
            u,z=np.where(idx)
            pairs=defaultdict(list)
            for a,b0 in zip(u,z):pairs[videos[a],videos[b0]].append((a,b0))
            for j,label in enumerate(layers):
                out=[]
                for region in range(3):
                    feats=X[ii,region,j]
                    g=feats@feats.T
                    s=(g>1e-7)+.5*(np.abs(g)<=1e-7)
                    means={joint:np.mean([s[i,h]for i,h in matches])for joint,matches in pairs.items()}
                    out.append(means)
                # Each distinct eligible cross-scene video pair contributes equally.
                for pair in out[0]:
                    details.append(dict(scope=scope,contrast=name,layer=label,video_1=pair[0],video_2=pair[1],n=len(pairs[pair]),score=out[0][pair],shifted=out[1][pair],subtracted=out[2][pair]))
                by_scene=[]
                for scn in sorted(set(view)):
                    rem=[q for q in out[0]if scn not in (q[0][:2],q[1][:2])]
                    if rem:by_scene.append(np.mean([out[0][q]-out[1][q]for q in rem]))
                score=np.mean(list(out[0].values()));null=np.mean(list(out[1].values()))
                summary.append(dict(scope=scope,contrast=name,layer=label,samples=len(ii),scenes=len(set(view)),videos=len(set(videos)),
                    video_pairs=len(pairs),match=score,shifted=null,subtracted=np.mean(list(out[2].values())),dap_pmv=mean_by_video(cells,'dap_win'),difference=score-null,omit_scene_min=min(by_scene),omit_scene_max=max(by_scene)))
    save('matching_inputs',rows);save('matching_pairs',details);save('matching_summary',summary)
    for z in summary:
        print(z['scope'],z['contrast'],z['layer'],z['samples'],z['scenes'],z['videos'],z['video_pairs'],*[round(100*z[k],1)for k in ['match','shifted','subtracted','dap_pmv']])
if __name__=='__main__':
    pa=argparse.ArgumentParser()
    pa.add_argument('--cache',type=Path,default=Path('F:/基于语义的token压缩/qwen3vl8b-vision/pmv_cache'))
    args=pa.parse_args()
    dest.mkdir(exist_ok=True)
    detail()
    cached(args.cache)
