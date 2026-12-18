"""Integrity check for the portable study archive. Python + numpy, no model or frames."""
from study_robust import tab,paths,ROOT,read,policy_file,STAGES
from whole_score import V5,write
import numpy as np
import argparse,hashlib
from collections import Counter
def validate(local=True):
    base,extra=paths(ROOT/'results' if local else None)
    weights=base.parent/'weights'
    assert hashlib.sha256((ROOT/'data'/'v5.txt').read_bytes()).hexdigest()==V5
    one,two,three,four=[extra/k for k in ['1_norm','2_replace','3_hybrid','4_expand']]
    full=read(base/'reference.json')
    group={k:r['fold'] for k,r in full.items() if r['usable']}
    assert len(group)==100 and len({full[k]['sha256']for k in group})==100
    assert len(tab(one/'overview.csv'))==12
    assert len(tab(one/'cause_rows.csv'))==192 and len(tab(two/'qa_rows.csv'))==384
    for step in STAGES:
        folder=extra/STAGES[step][0]
        ck=read(folder/'checks.json')
        assert ck['indices_checked']==ck['runs']==len(STAGES[step][1])*200
        assert read(folder/'audit.json')['eligible']==100
    support=tab(four/'support.csv')
    assert len(support)==186
    details=read(four/'calibration.json')
    for r in details:
        assert r['held']!=group[r['video']]==r['fold']
        assert (r['y'] is None)==(r['kind']=='unlabelled_context')
    inventory=Counter()
    for r in support:
        if r['mode']=='frozen_pilot':continue
        rows=[s for s in details if s['c']==r['concept'] and s['held']==r['fold']]
        for y,f in [(1,'positive_videos'),(0,'negative_videos'),(None,'unlabelled_videos')]:
            assert int(r[f])==len(set(s['video'] for s in rows if s['y']==y))
        inventory[r['mode']]+=1
    for h in 'ABC':
        with np.load(weights/f'fold_{h}.npz')as X,np.load(four/f'fold_{h}.npz')as Y:
            assert Y['W'].shape==Y['U'].shape==(62,4096)
            assert np.isfinite(Y['W']).all() and np.isfinite(Y['U']).all()
            assert len(set(Y['ids']))==62
            take=[list(Y['ids']).index(k)for k in X['concepts']]
            assert np.array_equal(X['W'],Y['W'][take])
            assert np.array_equal(X['mu'],Y['U'][take])
    rows=tab(four/'per_video.csv')
    assert len(rows)==len(set((r['video'],r['method'])for r in rows))==2100
    methods=[r['method']for r in tab(four/'summary.csv')if r['subset']=='all']
    assert len(set(methods))==21
    dig=hashlib.sha256()
    for v,h in sorted(group.items()):
        original=read(base/'videos'/v/'full.json')
        for m in methods:
            p=policy_file(base,extra,v,m)
            q=read(p)
            assert q['video']==v and q['fold']==h and q['v5_hash']==V5
            assert q['frame_indices']==original['frame_indices'] and q['grid']==[27,15]
            assert q['prompt_tokens']-q['visual_kept']==original['prompt_tokens']-original['visual_full']
            dig.update(p.read_bytes())
            if m=='full':continue
            file=p.with_name(p.stem+'_indices.npy')
            ix=np.load(file,allow_pickle=False)
            assert ix[0]>=0 and np.all(np.diff(ix)>0)
            assert len(ix)==q['visual_kept'] and len(ix)//int(m.split('_')[1])==q['visual_full']//405
            assert np.all(np.bincount(ix//405,minlength=q['visual_full']//405)==int(m.split('_')[1]))
            dig.update(file.read_bytes())
    prev={r['method']:r for r in tab(four/'summary.csv') if r['subset']=='all'}
    for f in [base,two,three]:
        for row in tab(f/'summary.csv'):
            if row['subset']!='all':continue
            for k in ['strict_f1','inclusive_f1','category_f1','whole_actor_f1','exact_grouping']:
                assert float(row[k])==float(prev[row['method']][k])
    valid=sum(int(t['valid'])for t in rows)
    info=dict(videos=len(group),methods=len(methods),outputs=len(rows),valid=valid,indices=len(rows)-len(group),
              source_gradients_checked=len(details),frozen_pilot_verified=36,new_modes=dict(inventory),
              raw_and_indices_sha256=dig.hexdigest())
    print(info)
    write(extra/'verification.json',info)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--server',action='store_true')
    validate(not parser.parse_args().server)
