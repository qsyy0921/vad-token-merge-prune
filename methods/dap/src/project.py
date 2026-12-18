"""Full-FOV PMV projection. Annotations select evaluation times, never spatial tokens."""
from fit import *

def outdir(grid):return OUT/'maps'/f'{grid[0]}x{grid[1]}'
def filename(v,ns):return f'{v}_{ns[0]:03d}_{ns[1]:03d}.npz'
class Projector:
    def __init__(self,fold,cs,device):
        self.cs=cs
        W,U=load_vectors(fold,cs)
        self.W=torch.tensor(W,device=device)
        self.bias=torch.tensor((W*U).sum(1),device=device)
        gen=np.random.default_rng(seed('random-directions',fold))
        A=gen.normal(size=(len(cs),4096)).astype('float32')
        A*=np.linalg.norm(W,axis=1,keepdims=True)/np.linalg.norm(A,axis=1,keepdims=True)
        self.random=torch.tensor(A,device=device)
    def __call__(self,x):
        return x.float()@self.W.T-self.bias
    def null(self,x):
        return x.float()@self.random.T

def project(e,d,fold,grid):
    t0=time.time()
    path=outdir(grid)
    path.mkdir(parents=True,exist_ok=True)
    concepts=list(d.questions)
    p=Projector(fold,concepts,e.device)
    allkeys=sorted(set(d.key(k)for k,r in d.rows.items() if r['fold']==fold))
    keys=[(v,ns) for v,ns in allkeys if not (path/filename(v,ns)).exists()]
    N=grid[0]*grid[1]
    batch=max(1,2200//N)
    for i in range(0,len(keys),batch):
        group=keys[i:i+batch]
        pixels=np.concatenate([rescale(get_frames(v,ns),grid)for v,ns in group])
        x,z=e.encode(pixels,grid)
        x=x.reshape(len(group),N,4096)
        maps=p(x).cpu().numpy()
        rand=p.null(x).cpu().numpy()
        norm=x.float().norm(dim=-1).cpu().numpy()
        assert np.isfinite(maps).all()
        for j,(v,ns)in enumerate(group):
            dest=path/filename(v,ns)
            tmp=dest.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,s=maps[j],null=rand[j],norm=norm[j],concepts=concepts,fold=fold,ns=ns)
            tmp.replace(dest)
        del z,x
    print('PROJECT',fold,grid,len(keys),'pairs elapsed',round(time.time()-t0,1),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--folds',default='BAC')
    parser.add_argument('--primary',action='store_true')
    args=parser.parse_args()
    d=Campus();e=Engine()
    for grid in ([CFG['primary_grid']] if args.primary else CFG['resolutions']):
        for fold in args.folds:
            project(e,d,fold,grid)
    print('PROJECT COMPLETE')
