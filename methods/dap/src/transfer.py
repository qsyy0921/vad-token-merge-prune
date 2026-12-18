"""Diagnose geometry shift at the SAME held-out examples. No thresholds or directions refit."""
from intervene import *
@torch.no_grad()
def main():
    d=Campus();e=Engine()
    data=[];metrics=[];cs=list(d.questions)
    for h in 'BAC':
        project=Projector(h,cs,e.device)
        for c in ['O01','P06','O02','P05']:
            # Pick one example per eligible video in each group, independent of scores.
            selected=sample_rows(d,c,h,1,12)+sample_rows(d,c,h,0,12)
            rows=[]
            for r in selected:
                v,ns=r['video'],r['frames']
                ims=get_frames(v,ns)
                ci,boxes,wh=crop(ims,r['boxes'],r['cues'])
                g=CFG['crop_grid']
                x,z=e.encode(rescale(ci,g),g)
                ctx=e.tokens(d.questions[c],ns,d.meta[v]['fps'],g)
                direct=e.margin(ctx,x,z).item()
                score=pool(project(x)[:,cs.index(c)].cpu().numpy(),overlap(boxes,g,size=wh))
                fg=CFG['primary_grid']
                with np.load(outdir(fg)/filename(v,ns)) as f:
                    full=pool(f['s'][:,cs.index(c)],overlap(r['boxes'],fg))
                rows.append(dict(fold=h,concept=c,id=r['id'],video=v,y=r['y'],crop_qa=direct,
                                 crop_projection=score,full_projection=full))
            metrics.append(dict(fold=h,concept=c,n=len(rows),**{z:binary(rows,z)[0] for z in ['crop_qa','crop_projection','full_projection']}))
            data.extend(rows)
            table(OUT/'transfer.csv',metrics);table(OUT/'transfer_raw.csv',data)
            print('TRANSFER',metrics[-1],flush=True)
    print('TRANSFER COMPLETE')
if __name__=='__main__':main()
