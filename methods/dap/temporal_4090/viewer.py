"""Standalone review of all allocation traces. For the seven decoding clips, embed the first raw JPEG of each pair."""
from score import *
from campus import DS
import base64,argparse
def main():
    par=argparse.ArgumentParser()
    par.add_argument('--local',action='store_true');par.add_argument('--extra',action='store_true')
    par.add_argument('--frames',type=Path,default=DS/'testing/frames')
    args=par.parse_args()
    markers,_=load()
    summary={r['method']:r for r in tab(A/'summary.csv')}
    coverage={r['method']+'_'+r['k']:float(r['pixels'])for r in tab(D/'diagnostics/coverage.csv')if r['scope']=='all'}
    spatial=tab(D/'diagnostics/pixel_paired.csv')
    for r in spatial:
        if r['scope']=='all' and r['first']=='semantic':
            coverage["semloc_"+r["budget"]]=float(r["first_value"]);coverage["motionloc_"+r["budget"]]=float(r["second_value"])
        if r['scope']=='all' and r['second']=='shifted':coverage["spatialshift_"+r["budget"]]=float(r["second_value"])
    if (D/'pixel_summary.csv').exists():
        coverage.update({r['method']:float(r['pixels'])for r in tab(D/'pixel_summary.csv')})
    spec=w.read(D/'selection_spec.json')
    data=dict(videos={},metrics={},cues=spec['cues'],summaries=tab(D/'diagnostics/label_summary.csv'),demo=V)
    for m,r in summary.items():
        data['metrics'][m]=[float(r['category_f1']),float(r['strict_f1']),int(r['whole_multi']),coverage.get(m)]
    ev=defaultdict(dict)
    for row in tab(ROOT/'data/binding_events.csv'):
        ev[row['video']][row['event']]=[int(row['start']),int(row['end']),row['label']]
    for v in [*V,*sorted(set(ev)-set(V))]:
        masks,ns,s,m,x=plans(v)
        quotas={n:z.sum(1).tolist()for n,z in masks.items()}
        video=dict(ns=ns,quota=quotas,ev=list(ev[v].values()),sem=x.astype(float).round(5).tolist(),motion=m.astype(float).round(5).tolist(),signal=s.astype(float).round(5).tolist())
        if v in V:
            video['thumb']=[base64.b64encode((args.frames/v/f'{n:03d}.jpg').read_bytes()).decode() for n in ns[::2]]
            video['masks']={k:[base64.b64encode(r.tobytes()).decode()for r in np.packbits(z,axis=1,bitorder='little')]for k,z in masks.items()}
            video['ref']={p:[r['desc'],r['labels']] for p,r in refs[v]['actors'].items()}
            video['answers']={}
            for name in masks:
                root=D/'supplement' if name.rsplit('_',1)[0]in MORE else D
                r=w.read(root/f'videos/{v}/{name}.json')
                labels,aa,valid,_=w.decoded(r)
                video['answers'][name]=dict(labels=labels,people=[[markers.get(w.key(v,a),'-'),a['desc'],a['labels'],a['detail'],a['reason']]for a in aa],valid=valid)
        data['videos'][v]=video
    html=Path(__file__).with_name('timeline.html').read_text('utf8')
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('<',r'\u003c')
    (D/'timeline.html').write_text(html.replace('__DATA__',payload),encoding='utf8',newline='\n')
    print('VIEW OK',len(data['videos']),len(payload))
if __name__=='__main__':main()

