"""Portable comparison view. JPEG bytes are unchanged, token masks are overlaid in the browser."""
from whole_score import *
import base64

def csvrows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def build(base,frames):
    refs=read(base/'reference.json')
    rows=load(base,refs)
    detail={(r['video'],r['method']):r for r in csvrows(base/'per_video.csv')}
    marks=read(base/'identity_review.json')
    mapping=mark_codes(refs,packets(refs,rows),marks)
    data=dict(methods=METHODS,labels=LABELS,summary=csvrows(base/'summary.csv'),
        perclass=[r for r in csvrows(base/'per_class.csv') if r['subset']=='all'],
        videos={},coverage=[r for r in csvrows(base/'coverage.csv') if r['action']=='all'])
    for v,ref in sorted(refs.items()):
        ns=rows[v,'full']['frame_indices']
        # Display only. The actor's representative frame never enters inference or token selection.
        targets={name:a['frame'] for name,a in ref['actors'].items()} or {'中段':ns[len(ns)//2]}
        times={}
        for name,target in targets.items():
            t=min(range(len(ns)),key=lambda j:abs(ns[j]-target))//2
            times.setdefault(t,[]).append(name)
        f=[frame for t in times for frame in ns[2*t:2*t+2]]
        labels=[' / '.join(names) for names in times.values() for _ in range(2)]
        images=[base64.b64encode((frames/v/f'{n:03d}.jpg').read_bytes()).decode() for n in f]
        outputs={}
        for m in METHODS:
            r=rows[v,m]
            cat,actors,valid,schema=decoded(r)
            for a in actors:a['match']=mapping.get(key(v,a),'-')
            mask=[]
            if m!='full':
                ids=np.load(base/'videos'/v/(m+'_indices.npy'),allow_pickle=False)
                mask=[(ids[ids//405==t]%405).tolist() for t in times]
                assert all(len(x)==int(m.split('_')[1]) for x in mask)
            q=detail.get((v,m),{})
            outputs[m]=dict(labels=cat,actors=actors,valid=valid,ok=schema,exact=q.get('exact'),
                            kept=r['visual_kept'],total=r['visual_full'],strict=q.get('actor_strict'),
                            count=q.get('actor_gt'),mask=mask,raw=r['answer'])
        data['videos'][v]=dict(ref=ref,frames=f,pair_names=labels,images=images,answers=outputs)
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    src=(ROOT/'src/whole_view.html').read_text('utf8')
    assert src.count('/*DATA*/')==1
    (base/'compare.html').write_text(src.replace('/*DATA*/',payload),'utf8')
    print('comparison ready',len(data['videos']),'videos')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,default=DEFAULT)
    ap.add_argument('--frames',type=Path,default=Path(read(ROOT/'configs/default.json')['dataset'])/'testing'/'frames')
    args=ap.parse_args()
    build(args.base,args.frames)
