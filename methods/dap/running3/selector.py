"""Use with new uncompressed Qwen3-VL outputs. Requires the two frozen probe files, no references."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from layers import program
BASE_IDS='O01 O02 O03 P02 P05 P06 S01 S02 S07 R01 R05 R06'.split()
@torch.no_grad()
def process(x,zz,p,mat):
    T=len(x)//405;latent={};raw=[];fgn=[]
    W=torch.tensor(p['W'],device=x.device);U=torch.tensor(p['U'],device=x.device)
    for j,stream in enumerate([x,*zz]):
        a=stream.float().reshape(T,405,-1)
        s=a@W[:,j].T-(W[:,j]*U[:,j]).sum(-1)
        assert torch.isfinite(s).all()
        raw.append(s.cpu().numpy())
        # Stationary-camera foreground strength, using no frames other than the input clip.
        y=F.normalize(a,dim=-1)
        fg=1-(y*F.normalize(y.mean(0,keepdim=True),dim=-1)).sum(-1)
        fgn.append(fg.clamp_min(0).cpu().numpy())
        if j<3:
            y=a-a.mean(1,keepdim=True)
            emb=F.normalize(y@mat[j],dim=-1)
            latent[['app','d8','d16'][j]]=emb.half().cpu().numpy()
        del a,y
    return dict(**latent,raw=np.stack(raw),fg=np.stack(fgn),queries=p['ids'])
class EventSelector:
    def __init__(self,legacy,body,device='cuda'):
        self.device=torch.device(device)
        self.probe=dict(np.load(body))
        old=dict(np.load(legacy))
        assert old['W'].shape==(62,4096) and self.probe['W'].shape==(10,4,4096)
        self.ids=old['ids'];self.base=[list(self.ids).index(c)for c in BASE_IDS]
        self.W=torch.as_tensor(old['W'],device=self.device,dtype=torch.float32)
        self.b=(self.W*torch.as_tensor(old['U'],device=self.device,dtype=torch.float32)).sum(1)
        rng=np.random.default_rng(61127)
        self.projections=[torch.tensor(rng.standard_normal((4096,k),dtype='f')/np.sqrt(float(k)),device=self.device,dtype=torch.float32)for k in [256,96,96]]
    @torch.no_grad()
    def __call__(self,pmv,deepstack,ns,fps,budget=202,method='event'):
        """Pass a flat [T*405,4096] PMV tensor and three aligned original streams.
        Returns a 1-D bool index, candidate tracks and traces for one clip.
        Call Engine.decoder_input(context, pmv, deepstack, keep) on the original tensors.
        """
        ns=np.asarray(ns)
        if len(ns)<2 or len(ns)%2 or fps<=0 or np.any(np.diff(ns)<0):raise ValueError('invalid frame timestamps')
        if budget not in (101,202):raise ValueError('budget must be 101 or 202')
        T=len(ns)//2
        if len(deepstack)!=3 or any(z.shape!=(405*T,4096) for z in [pmv,*deepstack]):raise ValueError('expected 27x15 and three aligned streams')
        if any(z.device!=self.W.device for z in [pmv,*deepstack]):raise ValueError('probe/input device mismatch')
        f=process(pmv,deepstack,self.probe,self.projections);f.update(ns=ns,fps=fps)
        x=pmv.float()
        s=x@self.W.T-self.b
        sub=x@self.W[self.base].T-self.b[self.base]
        steps=[]
        for z in [pmv,*deepstack]:
            a=F.normalize(z.float().reshape(T,405,-1),dim=-1)
            dist=(1-(a[1:]*a[:-1]).sum(-1)).clamp(0,2)
            change=torch.zeros((T,405),device=x.device)
            change[1:]=dist;change[:-1]=torch.maximum(change[:-1],dist)
            steps.append(change.cpu().numpy())
        a=dict(ns=ns,ids=self.ids,s=s.reshape(T,405,-1).cpu().numpy(),base=sub.reshape(T,405,-1).cpu().numpy(),change=np.stack(steps))
        masks,tracks,trace=program(a,f)
        result=masks[method,budget].ravel()
        assert result.sum()==T*budget
        return result,tracks,trace
