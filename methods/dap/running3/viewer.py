"""Create an offline interactive viewer. JPEGs are loaded from the existing sampled frame tree."""
import argparse,json,base64,sys,csv
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from campus import read,jl
R=ROOT/'results/running3'
def b64(a):return base64.b64encode(a.tobytes()).decode('ascii')
def readcsv(f):
    with f.open(encoding='utf-8-sig')as src:return list(csv.DictReader(src))
def page(folder):
    data={};events=readcsv(ROOT/'data/binding_events.csv')
    refs=read(ROOT/'results/whole/reference.json')
    hand={}
    for z in jl(ROOT/'data/binding_pairs.jsonl'):hand[z['video'],z['time_group'],z['subject']]=z['boxes']
    for z in readcsv(ROOT/'data/screened.csv'):
        if z['concept']=='O01'and z['label']=='1':
            hand.setdefault((z['video'],int(z['time_group']),z['subject']),[json.loads(z['frame1_xyxy']),json.loads(z['frame2_xyxy'])])
    for v in sorted(x for x in refs if refs[x]['usable']):
        with np.load(R/'plans'/f'{v}.npz')as p:
            ns=p['ns'].reshape(-1,2);T=len(ns)
            boxes=[{} for _ in ns]
            for (s,t,who),u in hand.items():
                if s==v:boxes[t][who]=u
            acts=[q for q in events if q['video']==v and q['label']=='running']
            truth=[int(any(int(ev['start'])<=i<=int(ev['end']) for ev in acts for i in pair))for pair in ns]
            opts=['event','track','static','motion','semantic','eventflat','shift']
            masks={m+'_'+str(k):b64(p[m+'_'+str(k)]) for m in opts for k in [101,202]}
            with np.load(ROOT/f'results/temporal_4090/plans/{v}.npz')as old:
                for k in [101,202]:masks[f'joint_{k}']=b64(old[f'joint_{k}'])
            layers={k:b64(np.rint(255*np.clip(p[k].astype('f')/max(1e-6,float(np.quantile(p[k],.995))),0,1)).astype('uint8'))for k in ['static','person','leg','extend','lean','split','swing','bent','heel','foot','move','gait']}
            predicted={}
            for m,path in [('full',ROOT/f'results/whole/videos/{v}/full.json'),('semantic',ROOT/f'results/whole/videos/{v}/semantic_202.json'),('event',R/f'videos/{v}/event_202.json')]:
                if path.exists():predicted[m]=read(path)['parsed']
            candidates=[[]for _ in ns]
            for z in read(R/f'tracks/{v}.json'):
                candidates[z['t']].append([z['track'],*[round(z[k],3)for k in ['x','y','w','h','speed','relative','event']],z['phase'],z['span']])
            for n in np.unique(ns):assert (folder/v/f'{n:03d}.jpg').is_file()
            data[v]=dict(ns=ns.tolist(),ts=p['times'].round(2).tolist(),layers=layers,masks=masks,active=truth,truth=refs[v]['labels'],pred=predicted,
                         scores={k:p[k+'_score'].round(4).tolist()for k in ['static','motion','event']},tracks=candidates,boxes=boxes)
    html=Path(__file__).with_name('explore.html').read_text('utf8')
    blob=json.dumps(dict(base=folder.resolve().as_uri(),data=data),separators=(',',':'),ensure_ascii=False).replace('</','<\\/')
    (R/'explore.html').write_text(html.replace('/*DATA*/null',blob),'utf-8')
    print('VIEW',len(data),'files',sum(len(z['ns']) for z in data.values()),'answers',sum('event'in z['pred']for z in data.values()))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--frames',type=Path,default=Path('F:/基于语义的token压缩/shanghaitech-capus/test/frames'))
    page(ap.parse_args().frames)
