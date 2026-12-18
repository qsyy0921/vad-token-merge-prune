"""4090 relation checks with a second, independent PMV backward on every calibration crop.
Compare to L40S separately. Interventions use actual hidden states without a probe direction.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bind_gpu import *
def relation_fit(e,d):
    grid=CFG['crop_grid'];cs=PROBED
    for h in 'ABC':
        w0,_=load_vectors(h,cs)
        fitted=[];checks=[]
        for j,c in enumerate(cs):
            rows=d.calibration(c,h,CFG['shots'])
            by=defaultdict(list);pmv=defaultdict(list); individual=[]
            for i,r in enumerate(rows):
                v,ns=r['video'],r['frames']
                assert d.group[v]!=h
                im,b,sz=crop(get_frames(v,ns),r['boxes'],r['cues'])
                x,z=e.encode(rescale(im,grid),grid)
                context=e.tokens(d.questions[c],ns,d.meta[v]['fps'],grid)
                mask=overlap(b,grid,size=sz,mode='any')
                with torch.enable_grad():g=grad4(e,context,x,z,mask)
                by[v].append(g)
                with torch.enable_grad():old=e.gradient(context,x,z,mask)[0]
                pmv[v].append(old)
                individual.append(float(normalized(old)@normalized(g[0])))
                assert individual[-1]>.999,(h,c,v,individual[-1])
            mat=np.mean([np.mean(g,axis=0)for g in by.values()],axis=0)
            repeat=float(normalized(w0[j])@normalized(mat[0]))
            solo=np.mean([np.mean(g,axis=0)for g in pmv.values()],axis=0)
            check=float(normalized(solo)@normalized(mat[0]))
            assert check>.99,(h,c,check)
            checks.append(dict(concept=c,source_videos=sorted(by),reference_cos=repeat,legacy_pass=bool(repeat>.99),
                same_device_cos=check,minimum_per_pair=min(individual),examples=len(rows)))
            print('DIRECTION',h,c,'old',round(repeat,6),'same device',round(check,6),'n',len(rows),flush=True)
            mat[0]=solo
            fitted.append(mat)
        np.savez_compressed(STORE/f'relation_{h}.npz',W=np.stack(fitted),concepts=cs,streams=LAYER_NAMES)
        dump(STORE/f'relation_{h}.json',checks)
        print('CALIBRATION',h,flush=True)
@torch.no_grad()
def test_relation(e,d):
    obs=[];causes=[];legacy={h:load_vectors(h,PROBED)[0] for h in "ABC"}
    dirs={h:np.load(STORE/f'relation_{h}.npz')['W'] for h in 'ABC'}
    for b in d.bind:
        h=b['fold'];u=b['equipment_source_id'];neg=b['person_id']
        assert d.key(u)==d.key(neg)
        v,ns=d.key(u);assert h==d.group[v]
        x,z=e.encode(rescale(get_frames(v,ns),G),G)
        arr=four(x,z)
        for c in b['pair_labels']:
            part='P06'if c=='R06'else'O01'
            if not all((k,p)in d.screen and d.screen[k,p]['label']=='1' for k,p in [(u,c),(u,part),(neg,part)]):continue
            true,other=[weights(d.boxes(k,part))for k in [u,neg]]
            vector=dirs[h][PROBED.index(c)]
            raw=np.einsum('lnd,ld->ln',arr,vector)
            standardized=(raw-raw.mean(1,keepdims=True))/np.maximum(1e-8,raw.std(1,keepdims=True))
            flags=disjoint(true,other)
            old=arr[0]@legacy[h][PROBED.index(c)]
            old=(old-old.mean())/max(1e-8,old.std())
            modes={name:standardized[ix].mean(0)for name,ix in MODES.items()}
            modes['legacy_pmv']=old
            modes['legacy_joint']=(old+standardized[1:].sum(0))/4
            for name,s in modes.items():
                delta=float(s@(true-other))
                obs.append(dict(concept=c,method=name,video=v,fold=h,id=b['id'],difference=delta,
                  win=float(delta>0)+.5*float(delta==0),target=u,control=neg))
            if flags is None:continue
            ctx=e.tokens(ASK[c],ns,d.meta[v]['fps'],G)
            for name,ix in MODES.items():
                variants=[(x,z,None)]+[edited([x,*z],ix,g)for g in flags]
                m=batch_margin(e,ctx,variants)
                causes.append(dict(concept=c,method=name,video=v,fold=h,id=b['id'],n=len(flags[0]),
                    reference=m[0],target_drop=m[0]-m[1],control_drop=m[0]-m[2],delta=m[2]-m[1]))
    table(STORE/'binding_scores.csv',obs);table(STORE/'binding_interventions.csv',causes)
    report=[]
    for c in PROBED:
        for m in [*MODES,'legacy_pmv','legacy_joint']:
            a=[q for q in obs if q['method']==m and q['concept']==c]
            b=[q for q in causes if q['method']==m and q['concept']==c]
            p=by_video(a,'win');eff=by_video(b,'delta')
            drop,lo,hi=ci(eff.values())
            report.append(dict(concept=c,method=m,comparisons=len(a),videos=len(p),win=np.mean(list(p.values()))if p else '',
                intervention_pairs=len(b),intervention_videos=len(eff),drop_difference=drop,low=lo,high=hi))
    table(STORE/'binding_summary.csv',report)
    print('BINDING',len(obs),len(causes),flush=True)


if __name__=='__main__':
    d=Campus();e=Engine()
    validate_data(d,e)
    relation_fit(e,d)
    test_relation(e,d)

