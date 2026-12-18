"""Closed-answer DaP. No weight optimizer, labels select examples only."""
from engine import *
import argparse

def vector_dir(fold):return OUT/'directions'/fold
def fit(e,d,c,fold):
    t0=time.time()
    rows=d.calibration(c,fold,CFG['shots'])
    path=vector_dir(fold);path.mkdir(parents=True,exist_ok=True)
    out=path/(c+'.npz')
    grid=CFG['crop_grid']
    grad=[];centers=[]; details=[]
    for i,r in enumerate(rows):
        v,ns=r['video'],r['frames']
        assert fold!=d.group[v]
        im,local,sz=crop(get_frames(v,ns),r['boxes'],r['cues'])
        a=rescale(im,grid)
        x,z=e.encode(a,grid)
        context=e.tokens(d.questions[c],ns,d.meta[v]['fps'],grid)
        mask=overlap(local,grid,size=sz,mode='any')
        g,mu,margin=e.gradient(context,x,z,mask)
        grad.append(g);centers.append(mu)
        details.append(dict(**r,n_roi=int(mask.sum()),margin=margin,gradient_norm=float(np.linalg.norm(g))))
    # Each sign has equal shot count. Video contributions are averaged before averaging across videos.
    groups=collections.defaultdict(list)
    for i,r in enumerate(rows):groups[r['video']].append(i)
    def aggregate(x):
        return np.mean([np.mean(np.asarray(x)[v],axis=0)for v in groups.values()],axis=0).astype('float32')
    w=aggregate(grad);mu=aggregate(centers)
    y=np.array([r['y']for r in rows])
    assert y.mean()==.5 and w.shape==mu.shape==(4096,)and np.isfinite(w).all()
    norm=np.linalg.norm(w)
    assert norm>1e-9
    vals=(np.asarray(centers)-mu)@w
    dump(path/(c+'.json'),dict(concept=c,question=d.questions[c],held_out=fold,answers=e.answers,calibration=details,
         n_source_videos=len(groups),probe_norm=norm,elapsed_s=time.time()-t0))
    tmp=out.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,w=w,mu=mu,g=np.stack(grad),regions=np.stack(centers),y=y,logits=np.array([r['margin'] for r in details]))
    tmp.replace(out)
    print('FIT',fold,c,'n',len(rows),'videos',len(groups),'|w|',round(float(norm),4),'elapsed',round(time.time()-t0,1),'s',flush=True)
def load_vectors(fold,concepts):
    paths=vector_dir(fold)
    W=[];U=[]
    for c in concepts:
        arr=np.load(paths/(c+'.npz'))
        U.append(arr['mu']);W.append(arr['w'])
    return np.array(W),np.array(U)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',default='BAC')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--redo',action='store_true')
    args=parser.parse_args()
    d=Campus();e=Engine();e.check(d)
    for h in args.folds:
        for c in list(dict.fromkeys(CFG['pilot']+([]if args.pilot else list(d.questions)))):
            if args.redo or not (vector_dir(h)/(c+'.npz')).exists():fit(e,d,c,h)
    print('FIT COMPLETE')
if __name__=='__main__':main()
