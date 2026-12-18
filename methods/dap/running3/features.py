"""Out-of-scene Qwen3-VL gradients and compact descriptors. No event labels at application."""
from pathlib import Path
import os,sys,hashlib,csv,collections,time,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'temporal_4090')]
from campus import CFG,read,jl,table,dump,get_frames,overlap,crop,rescale
from extract import G,cohort,frames,encode,Engine
import torch
import torch.nn.functional as F
R=ROOT/'outputs/running3'
OLD=ROOT/'outputs/temporal_4090'
# One local query per concept, without the class name "running".
QUESTIONS={
'person':('O01','Is the central subject a person?'),
'torso':('P02','Does the central person have a visible torso?'),
'leg':('P05','Are the central person’s legs visible?'),
'foot':('P06','Is a foot or shoe of the central person visible?'),
'lean':('P02','Is the central person leaning forward at the waist?'),
'wide':('P05','Is the central person taking a wide stride?'),
'bent':('P05','Is at least one knee of the central person clearly bent?'),
'split':('P05','Are the central person’s legs separated, with one leg ahead of the other?'),
'arms':('P02','Is one arm of the central person positioned forward and the other backward, in an arm-swing pose?'),
'heel':('P06','Is a heel of the central person raised above the ground?')}
def key(v):return hashlib.sha256(('q3-61127-'+v).encode()).hexdigest()
def examples(folds):
    items=collections.defaultdict(dict)
    with (ROOT/'data/screened.csv').open(encoding='utf-8-sig')as f:
        for q in csv.DictReader(f):
            if q['concept'] in ['O01','P02','P05','P06'] and q['label']=='1':
                items[(q['video'],int(q['time_group']),q['id'])][q['concept']]=[json.loads(q['frame1_xyxy']),json.loads(q['frame2_xyxy'])]
    sel={}
    for (v,t,i),p in sorted(items.items(),key=lambda z:key(str(z[0]))):
        if v not in folds or len(p)!=4 or v in sel:continue
        boxes=np.array(sum(p.values(),[]))
        if max(boxes[:,2:].max(0)-boxes[:,:2].min(0))>=470:continue
        sel[v]=(t,i,p)
    for h in 'ABC':
        vs=sorted([v for v in sel if folds[v]==h],key=key)[:8]
        assert len(vs)==8
        for v in vs:yield v,*sel[v]
def calibrate(net,folds,mm):
    # All four gradients are evaluated jointly on unmodified PMV and aligned DS streams.
    grid=CFG['crop_grid']; records=[]; grads=[];centers=[];held=[]; provenance=[]
    for v,t,i,p in examples(folds):
        ns=frames(mm[v])[2*t:2*t+2];ims=get_frames(v,ns)
        im,_,size=crop(ims,p['O01'],sum(p.values(),[]))
        x,z=net.encode(rescale(im,grid),grid)
        parts=[x,*z]; gs=[];cs=[]
        for name,(part,query) in QUESTIONS.items():
            _,local,sz=crop(ims,p[part],sum(p.values(),[]))
            assert sz==size
            m=torch.as_tensor(overlap(local,grid,size,mode='any'),device=x.device)[:,None]
            off=torch.zeros((4,4096),device=x.device,requires_grad=True)
            vals=[(u.float()+m*off[j]).to(u.dtype)for j,u in enumerate(parts)]
            ctx=net.tokens(query,ns,mm[v]['fps'],grid)
            margin=net.margin(ctx,vals[0],vals[1:])
            g,=torch.autograd.grad(margin,off)
            assert torch.isfinite(g).all() and (g.norm(dim=1)>0).all()
            gs.append(g.cpu().numpy());cs.append(torch.stack([(u.float()*m).sum(0)/m.sum()for u in parts]).cpu().numpy())
            records.append(dict(video=v,t=t,id=i,fold=folds[v],query=name,part=part,margin=margin.item(),**{k:float(w) for k,w in zip(('pmv','ds8','ds16','ds24'),g.norm(dim=1))}))
        grads.append(gs);centers.append(cs);held.append(folds[v]);provenance.append(v)
        if len(grads)%4==0:print('CAL',len(grads),v,flush=True)
    table(R/'calibration.csv',records)
    for h in 'ABC':
        use=np.array(held)!=h; assert use.sum()==16
        w=np.asarray(grads)[use].mean(0);u=np.asarray(centers)[use].mean(0)
        assert w.shape==(len(QUESTIONS),4,4096)
        np.savez(R/f'probe_{h}.npz',W=w,U=u,ids=list(QUESTIONS),fit_videos=np.array(provenance)[use])
    dump(R/'questions.json',QUESTIONS)
@torch.no_grad()
def process(x,zz,p,mat):
    T=len(x)//405;latent={};raw=[];fgn=[]
    W=torch.tensor(p['W'],device='cuda');U=torch.tensor(p['U'],device='cuda')
    for j,stream in enumerate([x,*zz]):
        a=stream.float().view(T,405,-1)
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
def main():
    (R/'features').mkdir(parents=True,exist_ok=True)
    folds,mm=cohort();net=Engine()
    assert list(net.device_info['deepstack'])==[8,16,24]
    dump(R/'environment.json',net.device_info)
    if not (R/'questions.json').exists():calibrate(net,folds,mm)
    assert list(read(R/'questions.json'))==list(QUESTIONS)
    probes={h:dict(np.load(R/f'probe_{h}.npz')) for h in 'ABC'}
    rng=np.random.default_rng(61127)
    mats=[torch.tensor(rng.standard_normal((4096,k),dtype='f')/np.sqrt(float(k)),device='cuda',dtype=torch.float32) for k in [256,96,96]]
    print('START',time.time(),flush=True)
    start=time.time()
    for j,v in enumerate(sorted(folds),1):
        path=R/'features'/f'{v}.npz'
        if path.exists():continue
        h=folds[v];p=probes[h];assert all(folds[item]!=h for item in p['fit_videos'])
        ns=frames(mm[v])
        with np.load(OLD/'maps'/f'{v}.npz')as q:assert q['ns'].tolist()==ns and str(q['fold'])==h
        x,z=encode(net,v,mm[v])
        out=process(x,z,p,mats)
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,**out,ns=ns,fold=h,fps=mm[v]['fps'])
        tmp.replace(path);del out,x,z
        if j%5==0 or j<=3:print('MAP',j,v,round(time.time()-start,2),flush=True)
    print('FEATURES READY',flush=True)
if __name__=='__main__':main()
