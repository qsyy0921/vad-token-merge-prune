"""Build an offline evidence viewer from existing test JPEGs, boxes, and saved token selections."""
from audit import ann, pos, data, r, t, read, tab, save, np, defaultdict, rectangle, Path, dest
import argparse,base64,json
def build(frames):
    captions={};images={};groups=defaultdict(list);records=[]
    metadata={(x['video'],x['subject']):x for x in tab(dest/'running_actors.csv')}
    for i,a in ann.items():
        if a['source_action']=='running'and 'P06'in pos[i]:
            groups[a['video']].append(i)
    assert len(groups)==28
    for v in sorted(groups):
        vf=r/'whole/videos'/v
        full=read(vf/'full.json');sem=read(vf/'semantic_202.json')
        assert full['frame_indices']==sem['frame_indices']
        ns=np.array(full['frame_indices']).reshape(-1,2)
        submask=np.zeros(ns.shape[0]*405,dtype=np.uint8)
        submask[np.load(vf/'semantic_202_indices.npy')]=1
        sem_mask=submask.reshape(-1,405)
        assert (sem_mask.sum(1)==202).all()
        with np.load(t/f'plans/{v}.npz')as plan:
            assert np.array_equal(plan['ns'].reshape(-1,2),ns)
            joint=np.unpackbits(plan['joint_202'],axis=1,count=405,bitorder='little')
        out=t/f'videos/{v}/joint_202.json'
        js=read(out) if out.exists() else None
        if js:assert js['frame_indices']==full['frame_indices']
        pred={k:q['parsed'] if q else None for k,q in [('full',full),('sem',sem),('joint',js)]}
        pairs=[]
        for i in sorted(groups[v],key=lambda i:(ann[i]['time_group'],ann[i]['subject'])):
            a=ann[i]; ti=a['time_group'];who=a['subject']; u=metadata[v,who]
            assert ns[ti].tolist()==[z['frame'] for z in a['frames']]
            samples=[]
            for j,z in enumerate(a['frames']):
                f=z['frame'];img=f'{v}_{f}'
                if img not in images:images[img]=base64.b64encode((frames/z['file']).read_bytes()).decode()
                boxes={c:w[j].tolist()for c,w in pos[i].items() if c in ('O01','P02','P05','P06')}
                foot=boxes['P06']
                stats={k:float(rectangle(foot)@mask[ti])for k,mask in [('sem',sem_mask),('joint',joint)]}
                samples.append(dict(focus=z['boxes_xyxy'].get('O01',foot),frame=f,img=img,boxes=boxes,coverage=stats))
                records.append(dict(video=v,subject=who,id=i,frame=f,pair=ti,full_running=u['clip_full'],full_strict=u['strict_full'],
                              semantic_202_running=u['clip_semantic_202'],semantic_202_strict=u['strict_semantic_202'],
                              semantic_202_area=stats['sem'],joint_202_area=stats['joint'],joint_202_running=int('running'in pred['joint']['异常类别']) if js else ''))
            pairs.append(dict(flags=a['review_flags'],id=i,who=who,ti=ti,frames=samples,sem=sem_mask[ti].tolist(),joint=joint[ti].tolist(),
                              strict=dict(full=int(u['strict_full']),sem=int(u['strict_semantic_202']))))
        captions[v]=dict(pairs=pairs,pred=pred)
    assert len(records)==188 and len(set((x['video'],x['subject'])for x in records))==41
    save('foot_masks',records)
    print('frame boxes',len(records),'images',len(images))
    for method in ['semantic_202_area','joint_202_area']:
        for label in ['1','0']:
            z=[np.mean([row[method]for row in records if row['video']==v])for v in groups if next(row['full_running']for row in records if row['video']==v)==label]
            print(method,label,len(z),np.mean(z))
    page=(dest/'template.html').read_text('utf-8').replace('/*JSON*/null',json.dumps(dict(d=captions,images=images),ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
    (dest/'case.html').write_text(page,encoding='utf-8')
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--frames',type=Path,default=Path('F:/基于语义的token压缩/shanghaitech-capus'))
    build(ap.parse_args().frames)
