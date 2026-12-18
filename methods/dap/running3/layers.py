"""Qwen3-VL only. The selector receives visual arrays and timestamps. It never loads labels."""
import numpy as np
from functools import lru_cache
from collections import defaultdict
from math import exp,log
YY,XX=np.mgrid[0:15,0:27]
X=XX.ravel().astype('f')+.5
Y=YY.ravel().astype('f')+.5
def unit(x):
    return x/np.maximum(1e-7,np.linalg.norm(x,axis=-1,keepdims=True))
def robust(a):
    lo,hi=np.quantile(a,[.50,.995])
    return np.clip((a-lo)/max(hi-lo,1e-7),0,1.2).astype('f')
def adjust(x):
    # Remove persistent scene response and part of the shared question bias.
    d=x-np.median(x,axis=0,keepdims=True)
    z=d/np.maximum(np.sqrt(np.mean(d*d,axis=(0,1),keepdims=True)),1e-6)
    z=z-.55*z.mean(-1,keepdims=True)
    return np.clip(z/3,0,1.3).astype('f')
def shifted(z,dy=0,dx=0):
    a=z.reshape(-1,15,27)
    b=np.roll(a,(-dy,-dx),axis=(1,2))
    if dy>0:b[:,-dy:]=0
    if dy<0:b[:,:-dy]=0
    if dx>0:b[:,:,-dx:]=0
    if dx<0:b[:,:,:-dx]=0
    return b.reshape(z.shape)
def blur(z):
    return .56*z+.22*(shifted(z,0,1)+shifted(z,0,-1))
def body_maps(a,f):
    old=adjust(a['s']); q={k:old[:,:,j] for j,k in enumerate(a['ids'])}
    new=np.stack([adjust(u)for u in f['raw']])
    combine=.45*new[0]+.23*new[1]+.24*new[2]+.08*new[3]
    d={k:combine[:,:,j]for j,k in enumerate(f['queries'])}
    # The foot, heel and weak knee readouts are saved as diagnostics. No foot score can veto a token.
    obj=.45*q['P02']+.30*d['torso']+.15*d['person']+.10*q['O01']
    leg=.65*q['P05']+.25*d['leg']+.10*q['P07']
    extension=.40*q['S07']+.16*d['wide']+.16*d['split']+.10*q['S10']+.10*q['S11']+.08*q['S08']
    arm=.45*q['S18']+.30*d['arms']+.125*(q['S15']+q['S16'])
    lean=.7*q['S02']+.3*d['lean']
    pose=.61*extension+.19*arm+.20*lean
    fg=np.stack([robust(x)for x in f['fg']])
    activity=np.stack([robust(x) for x in a['change']])
    move=activity.mean(0)
    subject=.34*fg[0]+.26*fg[1]+.28*fg[2]+.12*fg[3]
    static=.36*leg+.25*obj+.29*pose+.1*np.maximum(leg,obj)
    # Spatial template generation is separate from the frame-independent probe responses.
    return dict(person=obj,leg=leg,pose=pose,extend=extension,arm=arm,lean=lean,static=static,move=move,fg=subject,
                bent=d['bent'],split=d['split'],swing=d['arms'],heel=d['heel'],foot=d['foot'])
def anchors(b,f):
    T=len(b['fg'])
    fg=b['fg']
    human=.70*fg+.15*b['move']+.15*robust(b['static'])
    upper=blur(.65*human+.35*robust(b['person']+.26*b['arm']))
    lower=blur(.57*human+.43*robust(b['leg']+.42*b['extend']))
    norm=blur(human)
    # Score upright templates at multiple image scales with explicit head/leg support.
    allsc=[]
    for shift in (1,2,3,4):
        score=.32*upper+.30*shifted(lower,shift)+.18*shifted(norm,-max(1,shift//2))+.20*shifted(norm,(shift+1)//2)
        score+=.10*shifted(norm,shift+1)-.04*(shifted(norm,shift+2)+shifted(norm,-shift-1))
        allsc.append(score)
    best=np.max(allsc,axis=0); ds=np.argmax(allsc,axis=0)+1
    # Random projections are used only to compare regions, never sent into the decoder.
    app=f['app'].astype('f')
    ref=np.mean(app,axis=0)
    local=np.concatenate([f['d8'],f['d16']],axis=2).astype('f')
    local-=local.mean(0,keepdims=True)
    out=[]
    for t in range(T):
        loc=[];score=best[t].copy()
        for j in range(6):
            i=int(np.argmax(score)); strength=float(score[i]);dx=ds[t,i]
            if strength<max(.115,best[t].max()*.32):break
            x=X[i];y=Y[i]
            height=float(1.95*dx+1.05);width=.43*height+.65
            near=(np.abs(X-x)<width*.56)&(np.abs(Y-y)<height*.34+.12)
            w=human[t,near]**2+1e-5
            x=.45*x+.55*np.average(X[near],weights=w)
            y=.70*y+.30*np.average(Y[near],weights=w)
            score[(np.abs(X-x)<max(2,width*.82))&(np.abs(Y-y)<max(2,height*.66))]=-2
            mid=y+.115*height
            # Coordinates in the moving candidate's frame of reference.
            xx=(X-x)/width; yy=(Y-mid)/height
            hw=np.exp(-((xx/.47)**2+(yy/.44)**2))*(.06+human[t])
            up=hw*np.exp(-((yy+.17)/.245)**2)
            down=hw*np.exp(-((yy-.27)/.195)**2)*(.4+b['leg'][t]+b['extend'][t])
            def weights(z):
                ix=np.where(z>max(1.e-8,z.max()*.04))[0];return ix,z[ix]/max(1.e-10,z[ix].sum())
            ui,uw=weights(up);li,lw=weights(down);ii,iw=weights(hw)
            u=unit(uw@app[t,ui]);person=unit(iw@app[t,ii])
            res=unit(uw@(app[t,ui]-ref[ui]))
            desc=unit(np.concatenate((.70*u,.55*person,.47*res)))
            dsupper=unit(uw@local[t,ui]);dslower=unit(lw@local[t,li])
            wleg=np.sqrt(float(lw@(xx[li]**2)))
            legpos=float(lw@xx[li])
            pose=float(.5*(lw@b['extend'][t,li])+.25*(uw@b['lean'][t,ui])+.25*(uw@b['arm'][t,ui]))
            ls=float(lw@b['leg'][t,li]);us=float(uw@b['person'][t,ui])
            loc.append(dict(t=t,c=j,x=float(x),y=float(mid),h=height,w=float(width),strength=strength,
                    desc=desc,upper=dsupper,lower=dslower,spread=wleg,offset=legpos,pose=pose,leg=ls,body=us))
        out.append(loc)
    return out
def assignment(m):
    # Exact one-to-one partial matching for at most six candidates. Negative edges can be skipped.
    n,k=m.shape
    @lru_cache(None)
    def visit(i,mask):
        if i==n:return 0.,()
        best,sel=visit(i+1,mask)
        for j in range(k):
            if mask>>j&1 or m[i,j]<=0:continue
            val,ids=visit(i+1,mask|1<<j)
            if val+m[i,j]>best:best,sel=val+m[i,j],((i,j),)+ids
        return best,sel
    return visit(0,0)[1]
def connect(groups,times,spatial=False):
    by_id=defaultdict(list); next_id=0
    for t,cur in enumerate(groups):
        left=[hist[-1]for hist in by_id.values() if t-hist[-1]['t']<=2]
        cost=np.full((len(cur),len(left)),-1.)
        for i,r in enumerate(cur):
            for j,z in enumerate(left):
                dt=max(.01,times[t]-times[z['t']]);gap=t-z['t']
                scale=(r['h']+z['h'])*.5
                motion=np.array([r['x']-z['x'],r['y']-z['y']])
                dist=float(np.linalg.norm(motion))
                err=np.linalg.norm(motion-.72*np.array([z['dx'],z['dy']])*gap)
                if dist>min(13.,1.25+scale*4.8*dt) or abs(motion[1])>max(3,1.05*scale*gap):continue
                look=float(r['desc']@z['desc'])
                size=exp(-abs(log(r['h']/z['h'])))
                loc=exp(-err/(.85*scale*gap))
                score=(.65*look+.24*loc+.11*size-.315 if not spatial else .8*loc+.2*size-.41)
                if not spatial and look<.12:continue
                cost[i,j]=score-.06*(gap-1)
        matched=dict(assignment(cost))
        for i,r in enumerate(cur):
            r.update(dx=0.,dy=0.,speed=0.,confidence=0.,relative=0.,swing_delta=0.,local_delta=0.,id_sim=0.,consistent=.5,prev=-1)
            if i in matched:
                z=left[matched[i]];tid=z['track'];gap=t-z['t'];dt=max(.01,times[t]-times[z['t']])
                dx=r['x']-z['x'];dy=r['y']-z['y']
                speed=np.hypot(dx,dy)/(.5*(r['h']+z['h'])*dt)
                delta_l=1-float(r['lower']@z['lower'])
                delta_u=1-float(r['upper']@z['upper'])
                rel=np.clip(.75*delta_l-.38*delta_u,0.,1.)
                swing=min(1.,2.2*abs(r['spread']-z['spread'])+1.6*abs(r['offset']-z['offset'])+abs(r['pose']-z['pose']))
                cosine=(dx*z['dx']+dy*z['dy'])/(1e-5+np.hypot(dx,dy)*np.hypot(z['dx'],z['dy']))
                r.update(dx=dx/gap,dy=dy/gap,speed=float(speed),confidence=float(np.clip(cost[i,matched[i]]*2.7,0,1)),
                         relative=float(.48*swing+.52*rel),swing_delta=float(swing),local_delta=float(rel),prev=z['t'],
                         consistent=float((1+cosine)*.5),id_sim=float(r['desc']@z['desc']))
            else:
                tid=next_id;next_id+=1
            r.update(track=tid)
            by_id[tid].append(r)
    return by_id
def episodes(tracks):
    for tid,seq in tracks.items():
        for i,r in enumerate(seq):
            s=min(1.,r['speed']/1.85)
            confidence=.36+.64*r['confidence']
            v=(s**.78)*(.78+.22*r['consistent'])
            pose=np.clip(r['pose']*2.5,0,1)
            support=min(1.,r['strength']*1.65)
            r['point']=float(support*(.32*pose+.68*confidence*(.61*v+.39*r['relative'])*(.3+.7*v)))
        # Two incident transitions and a short temporal context assign support to both endpoints.
        signal=[]
        for i,r in enumerate(seq):
            u=seq[i:i+2];before=seq[max(0,i-1):i+2]
            signal.append(.58*max(z['point'] for z in u)+.42*np.mean([z['point'] for z in before]))
        for i,r in enumerate(seq):
            r['span']=len(seq)
            r['event']=float(signal[i]*(.38 if len(seq)==1 else 1.))
            r['phase']=0
            r['episode']=-1
        # Give each sufficiently supported local episode its own onset, peak and end.
        hot=[i for i,r in enumerate(seq)if r['event']>=.145]
        runs=[]
        for i in hot:
            if runs and i==runs[-1][-1]+1:runs[-1].append(i)
            else:runs.append([i])
        for k,run in enumerate(runs):
            if len(run)<2:continue
            for i in run:seq[i]['episode']=k
            peak=max(run[1:-1] or run,key=lambda i:seq[i]['event'])
            for i,flag in [(run[0],1),(peak,2),(run[-1],4)]:seq[i]['phase']|=flag
def paint(groups,b,T):
    per=np.zeros((T,405),'f');gait=per.copy();nod=per.copy();strength=np.zeros(T,'f')
    for t,loc in enumerate(groups):
        for z in loc:
            dx=(X-z['x'])/z['w'];dy=(Y-z['y'])/z['h']
            # Protect identity context and both sides of the lower-body region.
            head=np.exp(-((dx/.43)**2+((dy+.27)/.26)**2))
            body=np.exp(-((dx/.45)**2+((dy+.02)/.37)**2))
            legs=np.exp(-((dx/.65)**2+((dy-.31)/.245)**2))
            anchor=np.maximum(.86*head,np.maximum(.76*body,legs))
            shape=(.87+.13*b['static'][t])*anchor
            conf=z['strength']
            per[t]=np.maximum(per[t],shape*conf)
            bonus=.22 if z['phase'] else 0.
            event=z['event']
            strength[t]=max(strength[t],event*(1+bonus))
            amt=.32*conf+event*(1.2+bonus)
            # The track control keeps identity context, before using gait scores and episode bonuses.
            gait[t]=np.maximum(gait[t],shape*amt*(1+.28*z['local_delta']*legs))
            nod[t]=np.maximum(nod[t],shape*conf*(.55+.45*min(1,z['span']/3))*(.8+.2*z['confidence']))
    return per,nod,gait,strength
def order(base):
    # Original semantic round robin, extend through all tokens for use as a common fill order.
    n,c=base.shape;idx=np.argsort(-base,axis=0,kind='stable')
    ptr=[0]*c;seen=np.zeros(n,bool);out=[]
    for a in range(n):
        j=a%c
        while seen[idx[ptr[j],j]]:ptr[j]+=1
        i=idx[ptr[j],j];out.append(i);seen[i]=True
    return np.array(out)
def distribute(x,k):
    if np.ptp(x)<1.e-6:return np.full(len(x),k,int)
    # Preserve the total exactly, including odd T and identical scores.
    scale=max(float(np.max(np.abs(x-x.mean()))),1.e-6)
    q=k+.32*k*(x-x.mean())/scale
    b=np.floor(q).astype(int)
    n=k*len(b)-int(b.sum())
    assert 0<=n<=len(b)
    b[np.argsort(-(q-b),kind='stable')[:n]]+=1
    assert b.sum()==k*len(b) and b.min()>0 and b.max()<=405
    return b
def choose(idx,priority,budget):
    mask=np.zeros_like(priority,dtype=bool)
    for t,count in enumerate(budget):
        # Select at most 24% by foreground evidence. Zero-valued background cannot fill this quota.
        best=np.argsort(-priority[t],kind='stable')[:int(round(.24*count))]
        best=best[priority[t,best]>.012]
        mask[t,best]=True
        rest=idx[t,~mask[t,idx[t]]]
        mask[t,rest[:count-len(best)]]=True
    assert np.array_equal(mask.sum(1),budget)
    return mask
def program(a,f,pref=None,changes=None):
    T=len(a['s'])
    assert len(f['ns'])==2*T and np.array_equal(f['ns'],a['ns'])
    times=f['ns'].reshape(-1,2).mean(1)/float(f['fps'])
    maps=body_maps(a,f)
    groups=anchors(maps,f)
    # The null reuses the exact proposals, with identity similarity disabled.
    loc_only=[[dict(z)for z in g]for g in groups]
    connect(loc_only,times,True)
    tracks=connect(groups,times)
    episodes(tracks)
    attr,trk,event,strength=paint(groups,maps,T)
    idx=np.stack([order(u) for u in a['base']])
    if pref is not None:
        for k in [101,202]:
            changes['diff_'+str(k)]=int((~np.take_along_axis(pref[k],idx[:,:k],axis=1)).sum())
        tier=(~pref[101]).astype(int)+(~pref[202]).astype(int)
        ix=np.argsort(np.take_along_axis(tier,idx,axis=1),kind='stable')
        idx=np.take_along_axis(idx,ix,axis=1)
    hit=maps['move'];ms=np.partition(hit,-6,axis=1)[:,-6:].mean(1)
    ss=maps['static'];prior=np.partition(ss,-6,axis=1)[:,-6:].mean(1)
    smooth=lambda x:np.convolve(np.pad(x,(1,1),mode='edge'),[.2,.6,.2],mode='valid')
    strength=.75*strength+.25*smooth(strength)
    masks={}
    for k in [101,202]:
        fixed=np.full(T,k);alloc=distribute(strength,k)
        base=np.zeros((T,405),bool);np.put_along_axis(base,idx[:,:k],True,axis=1)
        masks['semantic',k]=base
        for name,score,q in [('static',attr,fixed),('track',trk,fixed),('motion',hit,distribute(smooth(ms),k)),
                              ('event',event,alloc),('shift',event,np.roll(alloc,T//2)),('eventflat',event,fixed)]:
            masks[name,k]=choose(idx,score,q)
        for (m,b),z in masks.items():assert z.shape==(T,405)and z.sum()==b*T
    rows=[]
    for t,g in enumerate(groups):
        for r,loc in zip(g,loc_only[t]):
            rec={k:w for k,w in r.items()if k not in ['desc','upper','lower']}
            rec['spatial_id']=loc['track'];rows.append(rec)
    return masks,rows,dict(ns=f['ns'],times=times,static_score=prior,motion_score=smooth(ms),event_score=strength,
                            gait=event,anchor=attr,track_map=trk,**maps)
