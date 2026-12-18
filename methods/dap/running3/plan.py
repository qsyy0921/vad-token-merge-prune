"""Build all budgets and logs independently of evaluation. Check exact legacy index parity."""
import os,sys,json,csv,time,hashlib
from pathlib import Path
import numpy as np
from layers import program
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from campus import dump,table,read
R=ROOT/'outputs/running3'
A=ROOT/'outputs/temporal_4090/maps'
def main():
    for d in ['plans','tracks']: (R/d).mkdir(parents=True,exist_ok=True)
    meta={q['id']:q['held_out_fold']for q in read(ROOT/'data/folds.json')['membership'] if q['usable']}
    audit=[]
    for j,(v,h)in enumerate(sorted(meta.items()),1):
        ff=R/'features'/f'{v}.npz'
        end=time.time()+420
        while not ff.exists():
            if time.time()>end:raise TimeoutError(v)
            time.sleep(1.)
        with np.load(A/f'{v}.npz')as p,np.load(ff)as u:
            assert str(p['fold'])==h==str(u['fold'])
            a=dict(p);f=dict(u)
        start=time.time()
        # Lock the two reference prefixes to the saved historical, label-free PMV indices.
        # Keep the newly computed score order within each prefix. Record all differences.
        pref={};changes={}
        for k in [101,202]:
            ref=np.load(ROOT/f'outputs/main/whole/videos/{v}/semantic_{k}_indices.npy')
            mask=np.zeros(a['base'].shape[:2],bool);mask.ravel()[ref]=1
            assert np.all(mask.sum(1)==k)
            pref[k]=mask
        assert not np.any(pref[101]&~pref[202])
        masks,rows,info=program(a,f,pref,changes)
        for k in [101,202]:
            ref=np.load(ROOT/f'outputs/main/whole/videos/{v}/semantic_{k}_indices.npy')
            assert np.array_equal(np.flatnonzero(masks['semantic',k]),ref),(v,k)
        groups=len(info['times'])
        numbers=[len(set(z['track']for z in rows)),sum(z['span']>=2 for z in rows)]
        packed={f'{m}_{k}':np.packbits(mask,axis=1,bitorder='little') for (m,k),mask in masks.items()}
        stats=dict(video=v,fold=h,T=groups,candidates=len(rows),tracks=numbers[0],linked=numbers[1],episodes=len({(q['track'],q['episode'])for q in rows if q['episode']>=0}),seconds=time.time()-start,parity=1,**changes)
        audit.append(stats)
        path=R/'plans'/f'{v}.npz'
        tmp=path.with_suffix('.tmp.npz')
        dump(R/f'tracks/{v}.json',rows)
        np.savez_compressed(tmp,**packed,**{key:val.astype('float16') if np.ndim(val)==2 else val for key,val in info.items()},fold=h)
        tmp.replace(path)
        if j<=3 or j%10==0:print('PLAN',j,stats,flush=True)
    table(R/'plan_check.csv',audit)
    dump(R/'selection.json',dict(sources={n:hashlib.sha256((Path(__file__).parent/n).read_bytes()).hexdigest() for n in ('layers.py','plan.py','features.py')},budgets=[101,202],videos=len(audit),pairs=sum(q['T'] for q in audit),prior='semantic',legacy_equal=all(z['parity']for z in audit)))
if __name__=='__main__':main()
