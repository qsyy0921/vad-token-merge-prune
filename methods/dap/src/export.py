"""Validate the evaluated artifacts and export small portable matrices for inference."""
from campus import *
def validate():
    d=Campus()
    info=read(OUT/'check.json')
    assert info['gradient_cosine']>.9999 and info['keep100_hidden_error']==0 and info['max_logit_error']==0
    answers=read(OUT/'v5_check.json')
    assert answers['official']==answers['keep100']==answers['unpruned']
    grid_count={}
    for grid in CFG['resolutions']:
        key=f'{grid[0]}x{grid[1]}'
        paths=list((OUT/'maps'/key).glob('*.npz'))
        grid_count[key]=len(paths)
        assert len(paths)==303
        for f in paths:
            with np.load(f) as t:
                assert t['s'].shape==(np.prod(grid),12) and np.isfinite(t['s']).all()
                assert t['fold']==d.group[f.stem[:7]]
    out=OUT/'weights'
    out.mkdir(exist_ok=True)
    for h in 'ABC':
        mats=[];cent=[]
        for c in d.questions:
            z=OUT/'directions'/h
            obj=read(z/(c+'.json'))
            assert obj['question']==d.questions[c]
            assert all(d.group[r['video']]!=h for r in obj['calibration'])
            with np.load(z/(c+'.npz'))as a:
                mats.append(a['w']);cent.append(a['mu'])
                assert len(a['g'])==len(obj['calibration'])
        W=np.stack(mats);mu=np.stack(cent)
        assert W.shape==(12,4096) and np.isfinite(W).all()
        np.savez(out/f'fold_{h}.npz',concepts=list(d.questions),W=W,mu=mu,b=(W*mu).sum(1))
        dump(out/f'fold_{h}.json',dict(held_out=h,questions=d.questions,
            videos=[k for k,v in d.group.items() if v==h],calibration_pool=[k for k,v in d.group.items() if v!=h]))
    video_count=0
    # This export checks the pilot. whole_score.audit covers all full-run files and supplemental scenes.
    pilot=set(read(ROOT/'configs/pilot_review.json'))
    for f in (OUT/'videos').glob('*/*.json'):
        if f.parent.name not in pilot:continue
        r=read(f)
        assert r['fold']==d.group[r['video']] and r['strict_json']
        assert r['visual_full']==405*len(r['frame_indices'])//2
        if r['policy']!='full':
            ids=np.load(f.with_name(f.stem+'_indices.npy'))
            assert (np.diff(ids)>0).all() and ids[0]>=0 and ids[-1]<r['visual_full'] and len(ids)==r['visual_kept']
            assert np.all(np.bincount(ids//405)==int(f.stem.split('_')[-1]))
            full=read(f.parent/'full.json')
            assert r['prompt_tokens']-r['visual_kept']==full['prompt_tokens']-full['visual_kept']
            assert full['frame_indices']==r['frame_indices'] and full['v5_hash']==r['v5_hash']
        video_count+=1
    files=[*D.glob('*.*'),*ROOT.glob('configs/*'),*ROOT.glob('src/*.py'),*ROOT.glob('src/*.html'),*ROOT.glob('tests/*.py')]
    def sha(fp):return hashlib.sha256(fp.read_bytes()).hexdigest()
    summary=dict(frames_checked=d.verify(),derivatives=36,full_frame_maps=grid_count,full_video_outputs=video_count,
        prompt_sha256=sha(DS/'prompts/v5.txt'),inputs_sha256={str(fp.relative_to(ROOT)):sha(fp)for fp in files})
    dump(OUT/'checks.json',summary)
    print('Verified 36 probes,',grid_count,'maps,',video_count,'real full-video outputs')
if __name__=='__main__':validate()
