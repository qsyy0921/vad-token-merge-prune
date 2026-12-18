"""Unsupervised inference-time masks given fixed, out-of-scene probes. No labels, boxes or event times are inputs."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
CUES={
'bicycle':'O02 R01 R02 R03 P10',
'running':'P05 S02 S07 S08 S10 S18',
'skateboarding':'O03 P11 R05 R06',
'jumping':'S08 S09 S17 R18 R20',
'car':'O04 O05 P08',
'fighting':'R13 R14 R15 R16 R17',
'motorcycle':'O06 O07 R02 R04',
'falling':'S03 S04 S05 R19',
'throwing':'S14 S16 R11 R12',
'stroller':'O08 P12 R10',
'hand_truck':'O09 O10 R07 R08 R09'}
METHODS=['base','change','temporal','shift','local','joint','link','broken']
K=(101,202)
def neighbor(arr):
    x=arr.reshape(len(arr),15,27)
    z=np.pad(x,((0,0),(1,1),(1,1)),mode='edge')
    return sliding_window_view(z,(3,3),axis=(1,2)).max(axis=(-2,-1)).reshape(len(x),405)
def smooth(z):
    x=np.pad(z,((1,1),)+((0,0),)*(z.ndim-1),mode='edge')
    return .2*x[:-2]+.6*x[1:-1]+.2*x[2:]
def top(x,k):
    return np.partition(x,-k,axis=1)[:,-k:].mean(1)
def robust(x):
    lo,hi=np.quantile(x,[.5,.995])
    return np.clip((x-lo)/max(1e-7,hi-lo),0,1.5).astype('f')
def prior_maps(s,ids,change):
    # Remove persistent spatial background and attenuate shared, non-specific activation.
    lookup={key:i for i,key in enumerate(ids)}
    delta=s-np.median(s,axis=0,keepdims=True)
    scale=np.sqrt((delta**2).mean((0,1),keepdims=True))
    z=np.clip(delta/np.maximum(scale,1e-6),-6,6)
    z=np.clip((z-.65*z.mean(-1,keepdims=True))/3,0,1.5)
    def group(keys):
        cols=[lookup[x] for x in keys.split()]
        a=z[:,:,cols]
        return .5*a.mean(2)+.5*np.partition(a,-2,axis=2)[:,:,-2:].mean(2)
    human=neighbor(group('O01 P02 P05'))
    m=np.mean([robust(x) for x in change],axis=0)
    cues=[]
    for name,keys in CUES.items():
        q=group(keys)
        if name!='car':q=q*(.75+.25*np.minimum(1,human))
        cues.append(.82*q+.18*neighbor(q))
    cue=np.stack(cues,axis=-1)
    # Keep separate diagnostic traces before fusing with motion.
    single=smooth(top(cue,6))
    motion=smooth(top(m,6))
    strength=.75*top(single,2)+.25*motion
    fused=.75*cue+.25*m[:,:,None]
    return single,motion,strength,fused,m
def budgets(x,k):
    # Bounded, symmetric integer rank allocation. A flat signal gives exactly uniform quotas.
    n=len(x)
    if n==1 or np.ptp(x)<1e-8:return np.full(n,k,dtype=int)
    order=np.argsort(x,kind='stable')
    d=np.rint(np.linspace(-.45*k,.45*k,n)).astype(int)
    d[n//2:]=-d[:(n+1)//2][::-1]
    if n%2:d[n//2]=0
    out=np.empty(n,dtype=int);out[order]=k+d
    assert out.sum()==k*n and min(out)>0 and max(out)<=405
    return out
def descend(fuse,signals,wrong=False):
    # Two hops on a mutual best-match graph. Permute donors along the same edges for the negative control.
    fw,bw=signals['fw'],signals['bw'];to,back=signals['front'],signals['back']
    valid=(np.take_along_axis(back,to,axis=1)==np.arange(405))&(fw[...,0]>.2)&(fw[...,0]-fw[...,1]>.02)
    valid&=np.take_along_axis(bw[...,0]-bw[...,1],to,axis=1)>.02
    links=[]
    for t in range(len(to)):
        i=np.where(valid[t])[0];j=to[t,i]
        if len(i)>1:
            links.append((t,i,j if not wrong else np.roll(j,len(j)//2)))
    state=fuse.copy()
    for _ in range(2):
        new=state.copy()
        for t,i,j in links:
            new[t,i]=np.maximum(new[t,i],.86*state[t+1,j])
            new[t+1,j]=np.maximum(new[t+1,j],.86*state[t,i])
        state=new
    return .45*fuse+.55*state,sum(len(i)for _,i,_ in links)
def focus(arr):
    x=np.partition(arr,-2,axis=2)[:,:,-2:].mean(2)
    return .7*x+.3*neighbor(x)
def select(maps,combine):
    s,base,norm=maps['s'],maps['base'],maps['norm']
    ac,mo,time,fuse,motion_cells=prior_maps(s,maps['ids'],maps['change'])
    pos,n=descend(fuse,maps); neg,n1=descend(fuse,maps,True)
    assert n==n1
    weights=[focus(a) for a in [fuse,pos,neg]]
    idx=[np.argsort(-p,axis=1,kind='stable')for p in weights]
    T=len(time); out={}
    # Priority within a baseline mask uses the same 12 dimensions and norm, never annotation hints.
    rank=lambda x:np.argsort(np.argsort(x,axis=1,kind='stable'),axis=1,kind='stable')
    tie=.75*np.sort(rank(base),axis=2)[:,:,-3:].mean(2)+.25*rank(norm)
    for k in K:
        q=budgets(time,k);r=budgets(mo,k)
        quotas={'base':np.full(T,k),'temporal':q,'change':r,'shift':np.roll(q,T//2)}
        for m,qs in quotas.items():
            out[m,k]=np.stack([combine(base[t],norm[t],int(n0),.75)for t,n0 in enumerate(qs)])
        for method,parent,ix in [('local','base',0),('joint','temporal',0),('link','temporal',1),('broken','temporal',2)]:
            z=np.zeros((T,405),bool)
            for t,old in enumerate(out[parent,k]):
                budget=int(old.sum())
                cap=int(round(.25*budget))
                z[t,idx[ix][t,:cap]]=True
                pool=np.flatnonzero(old&~z[t])
                z[t,pool[np.argsort(-tie[t,pool],kind='stable')[:budget-cap]]]=True
            out[method,k]=z
        for method in METHODS:
            z=out[method,k]
            assert z.dtype==bool and z.shape==(T,405) and z.sum()==T*k
            assert (z.sum(1)>0).all() and (z.sum(1)<=405).all()
        assert np.array_equal(np.sort(out['shift',k].sum(1)),np.sort(q))
    return out,dict(semantic=ac,motion=mo,strength=time,edges=n,local=weights[0],link=weights[1],activity=motion_cells)

