"""Step 3. Frozen semantic and norm top-k, with exact shared/exclusive budget accounting."""
from replace import *

def semantic_order(score,k):
    rank=np.argsort(-score,axis=0,kind='stable')
    used=np.zeros(len(score),dtype=bool)
    at=[0]*score.shape[1];picks=[]
    while len(picks)<k:
        for j in range(len(at)):
            while used[rank[at[j],j]]:at[j]+=1
            p=rank[at[j],j];picks.append(p);used[p]=True
            if len(picks)==k:break
    return np.asarray(picks)

def neighborhood(score,budget,grid=(27,15)):
    # The generic O01 direction underperformed on the development data. Use P02 and P05 ranks instead.
    width,height=grid
    def pct(s):
        order=np.argsort(s,kind='stable');res=np.empty(len(s));res[order]=np.arange(len(s))
        return res/(len(s)-1)
    legs=pct(score[:,4]).reshape(height,width)
    padded=np.pad(legs,((0,2),(1,1)),constant_values=0.)
    below=np.maximum.reduce([padded[dy:dy+height,dx:dx+width]for dy in (0,1,2)for dx in (0,1,2)])
    prior=.5*pct(score[:,3])+.5*below.ravel()
    peaks=[]
    for i in np.argsort(-prior,kind='stable'):
        x,y=int(i%width),int(i//width)
        if any(max(abs(x-a),abs(y-b))<=2 for a,b in peaks):continue
        peaks.append((x,y))
        if len(peaks)==5:break
    # Spread the quota across these local maxima. Nearby vertical body context precedes corners.
    offsets=[(0,0),(0,1),(0,-1),(-1,0),(1,0),(0,2),(0,-2),(-1,1),(1,1),(-1,-1),(1,-1),
             (-1,2),(1,2),(-1,-2),(1,-2),(-2,0),(2,0),(-2,1),(2,1),(-2,-1),(2,-1)]
    out=np.zeros(width*height,bool)
    for dx,dy in offsets:
        for x,y in peaks:
            if 0<=x+dx<width and 0<=y+dy<height:
                out[(y+dy)*width+x+dx]=True
                if out.sum()==budget:return out
    for i in np.argsort(-prior,kind='stable'):
        out[i]=True
        if out.sum()==budget:return out
    raise RuntimeError('neighborhood')
def combine(s,n,k,share,near=False):
    si=semantic_order(s,k);ni=np.argsort(-n,kind='stable')[:k]
    S=np.zeros(len(n),bool);N=S.copy()
    S[si]=True;N[ni]=True
    a=S&N
    b=si[~N[si]];c=ni[~S[ni]]
    assert len(b)==len(c)
    nb=int(np.rint(len(b)*share))
    out=a.copy()
    out[b[:nb]]=True
    out[c[:len(c)-nb]]=True
    assert out.sum()==k
    if not near:return out
    from_human=neighborhood(s,round(.2*k))
    # Fill remaining slots only from the mix50 selections. Prefer evidence supported by both rankings.
    cost=np.full((len(n),2),k+1,dtype=int)
    cost[si,0]=np.arange(k);cost[ni,1]=np.arange(k)
    st=cost.sum(1)
    st[~out|from_human]=10*k
    left=k-int(from_human.sum())
    chosen=np.argsort(st,kind='stable')[:left]
    assert (out[chosen]&~from_human[chosen]).all()
    from_human[chosen]=True
    return from_human
def mixed(v,k,pol,example):
    ctx,x,z,sc,norm,ps,nt,meta=example
    assert meta['video']==v
    share=.5 if pol=='near' else int(pol[-2:])/100
    masks=np.stack([combine(s,n,k,share,pol=='near')for s,n in zip(sc,norm)])
    if pol=='mix75':
        assert np.array_equal(indices(sc,norm,v,k,'semantic'),indices_old(v,k,'semantic').ravel())
        assert np.array_equal(indices(sc,norm,v,k,'norm'),indices_old(v,k,'norm').ravel())
    return masks.ravel()
