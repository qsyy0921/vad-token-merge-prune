"""Export a self-contained viewer with original frames and actual PMV score ranks."""
from campus import *
import base64
def b64(data):return base64.b64encode(data).decode('ascii')
def main():
    d=Campus()
    # Prespecified anchor examples plus one positive per concept and fold, selected by id.
    chosen=[('001','O02'),('076','S07'),('156','O03'),('219','R01'),('N010','R01'),('N011','R01'),
            ('227','R05'),('N001','R06'),('N003','R05'),('N004','R06'),('204','S07'),('193','P05'),
            ('N047','P05'),('107','O02'),('N060','O02'),('062','O03')]
    for h in 'ABC':
        for c in d.questions:
            keys=[k for (k,q),r in d.screen.items() if q==c and r['fold']==h and r['label']=='1']
            if keys:chosen.append((min(keys),c))
    items=[];seen=set()
    for k,focus in chosen:
        if k in seen:continue
        seen.add(k)
        r=d.rows[k]
        v,ns=d.key(k)
        fr=[dict(image=b64((DS/f'testing/frames/{v}/{n:03d}.jpg').read_bytes()),frame=n,
                 boxes=dict(**f['boxes_xyxy'],**f['suggested_regions_xyxy'])) for n,f in zip(ns,r['frames'])]
        maps={}
        for gx,gy in CFG['resolutions']:
            with np.load(OUT/'maps'/f'{gx}x{gy}'/f'{v}_{ns[0]:03d}_{ns[1]:03d}.npz') as src:
                arr=src['s'].T.copy()
                assert list(src['concepts'])==list(d.questions)
                order=np.argsort(-arr,axis=1,kind='stable')
                rank=np.argsort(order,axis=1).astype('<u2')
                maps[str(gx)]=dict(w=gx,h=gy,ranks=b64(rank.tobytes()),values=b64(arr.astype('<f4').tobytes()))
        items.append(dict(k=k,focus=focus,v=v,subject=r['subject'],fold=r['fold'],frames=fr,labels=r['pair_labels'],
                          eligible=[c for c in d.questions if (k,c)in d.screen],maps=maps))
    desc={c['id']:c['semantic_zh']for c in read(D/'concepts.json')}
    payload=json.dumps(dict(names=desc,items=items),ensure_ascii=False,separators=(',',':'))
    html=(ROOT/'src/viewer.html').read_text('utf8')
    (OUT/'heatmaps.html').write_text(html.replace('PAYLOAD_HERE',payload),'utf8')
    print('example viewer',len(items))
if __name__=='__main__':main()
