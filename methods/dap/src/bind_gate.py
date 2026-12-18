"""Exploratory geometric switch. No evaluation ID is read to choose the stream."""
from bind_diagnostics import *
def trigger(records):
    return max((iou(x,y) for a,b in itertools.combinations(records,2)
                                 for x,y in zip(a['boxes'],b['boxes'])),default=0.)>=.25
def gate():
    panels=regions()
    key=lambda x:(x['panel'],x['video'],int(x['from_t']),int(x['to_t']),x['subject'])
    hits={};rows=[]
    switches={(panel,v,t):trigger(rr)for panel,g in panels.items()for v,ts in g.items()for t,rr in ts.items()}
    for r in tab(VIS/'retrieval.csv'):
        if r['method']in ['pmv','joint']:hits.setdefault(key(r),{})[r['method']]=r
    for (panel,v,t,u,p),data in hits.items():
        on=switches[panel,v,t] or switches[panel,v,u]
        use='joint' if on else 'pmv'
        rows.append(dict(panel=panel,video=v,t=t,u=u,subject=p,use_joint=int(on),pmv=float(data['pmv']['top1']),
                     joint=float(data['joint']['top1']),gate=float(data[use]['top1']),
                     gate_assignment=float(data[use]['one_to_one'])))
    out=[]
    for subset,group in [('multi',[r for r in rows if r['panel']=='multi']),
                         ('main',[r for r in rows if r['panel']=='main']),
                         ('other_videos',[r for r in rows if r['panel']=='main' and r['video'] not in MULTI])]:
        if not group:continue
        mean=lambda k:np.mean(list(by_video(group,k).values()))
        a,b=by_video(group,'gate'),by_video(group,'pmv')
        diff=[a[v]-b[v]for v in sorted(a)]
        delta,lo,hi=ci(diff)
        out.append(dict(panel=subset,videos=len(a),queries=len(group),joint_used=sum(r['use_joint']for r in group),
            pmv=mean('pmv'),joint=mean('joint'),gate=mean('gate'),one_to_one=mean('gate_assignment'),
            delta=delta,lo=lo,hi=hi,wins=sum(r['gate']>r['pmv']for r in group),losses=sum(r['gate']<r['pmv']for r in group)))
    table(VIS/'gate_examples.csv',rows)
    table(VIS/'gate_summary.csv',out)
    print(out)
if __name__=='__main__':gate()
