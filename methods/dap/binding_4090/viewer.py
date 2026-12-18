from pathlib import Path
import sys,os,json,hashlib,csv
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import bind_score as b,whole_score as w
from bind_core import MULTI,regions
from bind_local import tab
from collections import defaultdict,Counter
import numpy as np
local='--local' in sys.argv
base,extra=b.paths(ROOT/'results' if local else None)
dest=b.LOCAL/'gpu' if local else b.STORE

import base64,argparse,html
from campus import DS
from bind_analyze import window_events
from audit import setup
def compact(r,v,marks):
    cats,aa,valid,schema=w.decoded(r)
    return dict(c=cats,a=[[marks.get(w.key(v,x),'-'),x['desc'],x['labels'],x['detail'],x['reason']] for x in aa],
                ok=valid,schema=schema,n=r['visual_kept'],g=r['n_generated'],raw=r['answer'] if not valid else '')
def build(root):
    refs,rows,old,book=setup()
    marks={**old,**book}
    metrics={r['method']:r for r in tab(dest/'whole_summary.csv')}
    cov={r['method']:r for r in tab(dest/'analysis/box_means.csv') if r['box']=='active'}
    info={r['method']:r for r in tab(dest/'analysis/multi_summary.csv')}
    m={k:[float(s['category_f1']),float(s['strict_f1']),float(cov[k]['mean']),int(s['whole_multi']),
         float(s['inclusive_f1']),int(info[k]['strict_union'])] for k,s in metrics.items()}
    events=window_events()
    cases={}; ann=regions()['multi']
    windows=tab(dest/'windows.csv')
    for v in MULTI:
        mm={}; pred={}
        for (u,method,h),row in rows.items():
            if v!=u:continue
            pred.setdefault(h,{})[method]=compact(row,v,marks)
            if h!='whole':continue
            ids=np.load(dest/f'videos/{v}/{method}_indices.npy',allow_pickle=False)
            x=np.zeros(row['visual_full'],np.uint8);x[ids]=1
            mm[method]=x.reshape(-1,405)
        times=[]
        wi=[q for q in windows if v==q['video']]
        for t,rr in sorted(ann[v].items()):
            ns=rr[0]['frames']
            images=[base64.b64encode((root/v/f'{n:03d}.jpg').read_bytes()).decode()for n in ns]
            masks={k:base64.b64encode(np.packbits(x[t],bitorder='little')).decode() for k,x in mm.items()}
            times.append(dict(t=t,f=ns,img=images,mask=masks,box=[[q['subject'],q['boxes']]for q in rr]))
        people={t:[obj['desc'],obj['labels']] for t,obj in refs[v]['actors'].items()}
        cases[v]=dict(times=times,pred=pred,who=people,windows=wi,events=events[v],fold=refs[v]['fold'])
    data=dict(metrics=m,cases=cases)
    s=Path(__file__).with_name('viewer.html').read_text('utf-8')
    text=json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('<',r'\u003c')
    (dest/'compare_4090.html').write_text(s.replace('__PAYLOAD__',text),encoding='utf-8')
    print('VIEWER',len(cases),sum(len(c['times']) for c in cases.values()),len(text))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--local',action='store_true')
    ap.add_argument('--frames',type=Path,default=DS/'testing/frames')
    build(ap.parse_args().frames)

