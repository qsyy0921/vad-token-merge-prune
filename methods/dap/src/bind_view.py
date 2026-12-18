"""Offline viewer of real selected pair frames, identities, similarities and synchronized masks."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from bind_analyze import *
import base64,json
def run(root,folder):
    data=regions()['multi'];ev=window_events()
    source={'videos':{},'items':[],
            'summary':[r for r in tab(VIS/'retrieval_summary.csv') if r['scope']=='all'],
            'masks':tab(VIS/'masked_summary.csv'),'track':tab(VIS/'association_summary.csv'),
            'slices':tab(VIS/'identity_slices.csv'),'controls':tab(LOCAL/'retrieval_summary.csv')}
    for v,ts in data.items():
        frames={};features={};select={}
        for k in K:
            for m in ['mix75',*RULES]:
                if m=='mix75':mask=prior(v,k)
                else:
                    ids=np.load(VIS/'indices'/f'{v}_{m}_{k}.npy');mask=np.zeros_like(prior(v,k));mask.ravel()[ids]=True
                select[m+str(k)]={t:np.flatnonzero(mask[t]).tolist() for t in ts}
        for t,rr in ts.items():
            a=read_arr(folder,v,t)
            for r in rr:features[r['id']]=descriptor(a,r['boxes'])
            images=[base64.b64encode((root/'frames'/v/f'{f:03d}.jpg').read_bytes()).decode()for f in rr[0]['frames']]
            frames[t]=dict(ns=rr[0]['frames'],images=images,actors=[dict(id=r['subject'],boxes=r['boxes'],
                tags=sorted(active(ev[v],r['subject'],r['frames'])))for r in rr])
        source['videos'][v]=dict(frames=frames,select=select)
        for t,u in itertools.combinations(sorted(ts),2):
            src,dst=ts[t],ts[u]
            valid=[(i,j)for i,a in enumerate(src)for j,b in enumerate(dst)if a['subject']==b['subject']]
            if len(valid)<2:continue
            sim=np.array([[affinity(features[x['id']],features[y['id']])for y in dst]for x in src])
            for i,j in valid:
                y,z=[set(frames[t]['actors'][i]['tags']),set(frames[u]['actors'][j]['tags'])]
                vals={key:sim[i][:,ix].mean(1).tolist()for key,ix in MODES.items()}
                source['items'].append(dict(v=v,t=t,u=u,i=i,j=j,actor=src[i]['subject'],scores=vals,
                    change=bool(y and z and y.isdisjoint(z)),rescue=int(np.argmax(vals['pmv']))!=j and int(np.argmax(vals['joint']))==j,
                    loss=int(np.argmax(vals['pmv']))==j and int(np.argmax(vals['joint']))!=j))
    assert len(source['items'])==252
    tpl=(ROOT/'src/bind_view.html').read_text('utf8')
    payload=json.dumps(source,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (LOCAL/'compare.html').write_text(tpl.replace('/*DATA*/',payload),'utf8')
    print('VIEW READY',len(source['videos']),len(source['items']))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--test-root',type=Path,required=True)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    run(a.test_root,a.root)
