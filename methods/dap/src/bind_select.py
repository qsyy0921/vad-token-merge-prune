"""Keep the original four tensors. Scores and track prototypes are used only for selection."""
from bind_core import *
RULES=['frame','oracle_pmv','oracle_joint','shuffle_joint','link_pmv','link_joint']
def anchor_score(score,norm):
    # Only the pre-existing, frozen PMV DaP projection supplies the per-cell semantic prior.
    ranks=np.argsort(np.argsort(score,axis=0,kind='stable'),axis=0,kind='stable')/404.
    return .75*np.sort(ranks,axis=1)[:,-3:].mean(1)+.25*np.argsort(np.argsort(norm,kind='stable'),kind='stable')/404.
def address(entries,features,t,history,rule,streams):
    """Return persistent keys. link_* reads appearance and time but never supplied IDs."""
    if rule=='frame':return [None]*len(entries)
    if rule.startswith(('oracle','shuffle')):return [r['subject']for r in entries]
    valid=[h for h,s in history.items()if t-s['time']<=8]
    prev=[None]*len(entries)
    if valid:
        # One-to-one association with a reject option. No prior based on reference subject number.
        m=np.array([[affinity(f,history[h]['feat'])[streams].mean() for h in valid]for f in features])
        real=len(valid)
        m=np.hstack((m,np.full((len(m),len(m)),.15)))
        for i,j in assign(m) if m.shape[1]<=7 else assign_links(m):
            if j<real:prev[i]=valid[j]
    return [p if p is not None else f'T{t}_{i}'for i,p in enumerate(prev)]
def assign_links(m):
    # At most a few simultaneous people. Enumerate distinct real tracks, unlimited rejection.
    from functools import lru_cache
    n,k=m.shape;k-=n
    @lru_cache(None)
    def rec(i,used):
        if i==n:return 0.,()
        options=[]
        for j in [*range(k),k+i]:
            if j<k and used>>j&1:continue
            score,tail=rec(i+1,used|(1<<j) if j<k else used)
            options.append((m[i,j]+score,(j,)+tail))
        return max(options)
    return list(enumerate(rec(0,0)[1]))
def sanitize(feat):
    return normalized(feat-feat.mean(axis=1,keepdims=True))
def support_map(x,centroid):
    # Unit vectors from each stream have distinct bases. Compare only within a stream.
    return np.einsum('lnd,lsd->lns',x,centroid,optimize=True).mean(0)@np.array([.4,.35,.25])
def rank_frame(x,s,n,entries,t,rule,history,features=None):
    ids=[0] if rule.endswith('_pmv') else list(range(len(x)))
    if features is None:features=[descriptor(x,r['boxes'])for r in entries]
    keys=address(entries,features,t,history,rule,ids)
    memory=[history[k]['feat'] if k in history else None for k in keys]
    if rule=='shuffle_joint':
        # Rotate existing prototypes, not entire tracks. A global renaming would change nothing.
        ok=[i for i,m in enumerate(memory)if m is not None]
        if len(ok)>1:
            order=ok[1:]+ok[:1]
            memory0=memory.copy()
            for i,j in zip(ok,order):memory[i]=memory0[j]
    feat=sanitize(x[ids])
    prior=anchor_score(s,n)
    ww=np.stack([weights(r['boxes'])for r in entries])
    # Include a 1-cell context ring to preserve object interfaces without creating a new token.
    padded=np.pad(ww.reshape(len(entries),15,27),((0,0),(1,1),(1,1)))
    neighbors=np.maximum.reduce([padded[:,i:i+15,j:j+27]for i in range(3)for j in range(3)]).reshape(ww.shape)
    body=ww/np.maximum(ww.max(1,keepdims=True),1e-9)
    shared=np.minimum(1.,body.sum(0)-body)
    maps=[support_map(feat,mu[ids]) if mu is not None else None for mu in memory]
    ranked=[]
    for i,r in enumerate(entries):
        # Keep a geometric prior, but allow interfaces and cover hard identity evidence.
        strength=.40*prior+.32*body[i]+.08*shared[i]
        if maps[i] is not None:
            alternatives=[q for j,q in enumerate(maps)if i!=j and q is not None]
            rival=np.max(alternatives,axis=0) if alternatives else 0.
            strength+=.55*(maps[i]-.50*rival)
        cand=np.where(neighbors[i]>0)[0]
        ranked.append(cand[np.argsort(-strength[cand],kind='stable')])
    if rule!='frame':
        for k,f in zip(keys,features):
            # Correct references update the unshuffled bank even in the negative control.
            old=history[k]['feat'] if k in history else None
            history[k]=dict(feat=f if old is None else normalized(.5*old+.5*f),time=t)
    return ranked,keys,prior
def reserve(original,ranked,prior):
    """Up to 20% of the quota split evenly among boxes. Overlap consumes one position."""
    k=int(original.sum());cap=round(.20*k)
    keep=np.zeros_like(original,dtype=bool)
    if not ranked:return original.copy()
    # Do not exhaust a small local neighborhood. Otherwise every assignment selects the same cells.
    cap=min(cap,max(1,int(np.ceil(.40*len(np.unique(np.concatenate(ranked)))))))
    pos=[0]*len(ranked)
    while int(keep.sum())<cap:
        added=False
        for i,order in enumerate(ranked):
            while pos[i]<len(order) and keep[order[pos[i]]]:pos[i]+=1
            if pos[i]<len(order):
                keep[order[pos[i]]]=True;added=True
                if keep.sum()==cap:break
        if not added:break
    # Minimize changes outside the focused regions.
    idx=np.flatnonzero(original&~keep)
    keep[idx[np.argsort(-prior[idx],kind='stable')[:k-int(keep.sum())]]]=True
    assert keep.shape==(405,) and keep.sum()==k and (keep&~original).sum()<=cap
    return keep
def template_run(v,ts,source,base,policies=RULES):
    """source(t) -> 4 x 405 x D arrays, PMV scores and norms. Baseline for all other times."""
    selected={(p,k):m.copy() for p in policies for k,m in base.items()}
    mem={p:{}for p in policies}
    audit=[]
    for t in sorted(ts):
        entries=ts[t]
        x,s,n=source(t)
        assert x.shape[:2]==(4,405)and np.isfinite(x).all()
        features=[descriptor(x,r['boxes'])for r in entries]
        for p in policies:
            ranked,keys,prior=rank_frame(x,s,n,entries,t,p,mem[p],features)
            for k,m in base.items():
                zz=reserve(m[t],ranked,prior)
                selected[p,k][t]=zz
                audit.append(dict(video=v,t=t,method=p,budget=k,objects=len(entries),changes=int((zz&~m[t]).sum()),
                    reference='|'.join(r['subject']for r in entries),track='|'.join(str(k0) for k0 in keys)))
    for (p,k),mm in selected.items():assert (mm.sum(1)==k).all()
    return selected,audit
