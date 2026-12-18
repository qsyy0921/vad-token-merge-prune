"""Post-hoc controls. Selection sees the same per-video maps, no reference masks, tracks or labels."""
from pathlib import Path
import numpy as np
from policy import prior_maps,focus,neighbor,K
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/temporal_4090'
EX=OUT/'supplement'
MORE=['motionloc','semloc','spatialshift','motionboth','motmatched','semmatched']
NAMES=['base','joint',*MORE]
def compose(raw,old):
    _,_,_,fuse,d=prior_maps(raw['s'],raw['ids'],raw['change'])
    f=focus(fuse)
    rank=lambda x:np.argsort(np.argsort(x,axis=1,kind='stable'),axis=1,kind='stable')
    priority=.75*np.sort(rank(raw['base']),axis=2)[:,:,-3:].mean(2)+.25*rank(raw['norm'])
    scores={'motion':.7*d+.3*neighbor(d),'semantic':focus((fuse-.25*d[:,:,None])/.75),
            'shifted':np.roll(f.reshape(-1,15,27),13,axis=2).reshape(-1,405)}
    ranks={m:np.argsort(-s,axis=1,kind='stable')for m,s in scores.items()}
    ans={}
    for k in K:
        def orig(m):
            return np.unpackbits(old[f'{m}_{k}'],count=405,axis=1,bitorder='little').astype(bool)
        ans['base',k]=orig('base');ans['joint',k]=orig('joint')
        for name,parent,kind in [('motionloc','base','motion'),('semloc','base','semantic'),('spatialshift','base','shifted'),
                ('motionboth','change','motion'),('motmatched','temporal','motion'),('semmatched','temporal','semantic')]:
            source=orig(parent)
            z=np.zeros_like(source)
            for t,b in enumerate(source):
                n=int(b.sum());cap=round(.25*n)
                z[t,ranks[kind][t,:cap]]=True
                ix=np.flatnonzero(b&~z[t])
                z[t,ix[np.argsort(-priority[t,ix],kind='stable')[:n-cap]]]=True
            assert np.array_equal(source.sum(1),z.sum(1))
            ans[name,k]=z
    return ans
def plan():
    import json
    (EX/'plans').mkdir(exist_ok=True,parents=True)
    with (OUT/'selection_spec.json').open()as f:spec=json.load(f)
    total=0
    for path in sorted((OUT/'maps').glob('??_????.npz')):
        with np.load(path)as raw,np.load(OUT/'plans'/path.name)as old:
            a=compose(dict(raw),old)
            np.savez_compressed(EX/'plans'/path.name,ns=old['ns'],fold=old['fold'],**{f'{n}_{k}':np.packbits(q,axis=1,bitorder='little') for (n,k),q in a.items()})
        total+=1
    assert total==100
    print('SUPPLEMENT READY',total)
if __name__=='__main__':plan()

