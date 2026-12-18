"""Pair the two scoring modes within each DeepStack setting on the 101 scored clips."""
from viewer import read_csv
from reference import *
import numpy as np
def main():
    data=read_csv('per_video.csv')
    rows={(a['video'],a['method']):a for a in data if a['scope']=='reviewed101'}
    classes=[x for x in read_csv('per_category.csv') if x['scope']=='reviewed101']
    vc={(x['method'],x['label']):x for x in classes}
    vs=sorted({v for v,_ in rows})
    changes=[];differences=[];summary={}
    for flag,suffix in [('off',''),('on','_ds')]:
        a='mean'+suffix;b='patch'+suffix
        for v in vs:
            m,n=rows[v,a],rows[v,b]
            changes.append(dict(deepstack=flag,video=v,gt_classes=m['gt_classes'],mean_classes=m['pred_classes'],
              patch_classes=n['pred_classes'],gt=m['gt'],mean_hits=m['tp'],patch_hits=n['tp'],mean_pred=m['pred'],patch_pred=n['pred'],
              **{k+'_change':int(n[k])-int(m[k]) for k in ('category_exact','object_exact','tp','possible','pred','cap')}))
        subset=[x for x in changes if x['deepstack']==flag]
        def change(k):
            d=[x[k+'_change'] for x in subset]
            return dict(up=sum(n>0 for n in d),down=sum(n<0 for n in d),same=d.count(0))
        summary[flag]=dict(classes_changed=sum(x['mean_classes']!=x['patch_classes']for x in subset),**{k:change(k) for k in ('category_exact','object_exact','tp')})
        for c in sorted({x['label'] for x in classes}):
            u,w=vc[a,c],vc[b,c]
            differences.append(dict(deepstack=flag,label=c,gt=u['gt'],mean_hits=u['hits'],patch_hits=w['hits'],delta=int(w['hits'])-int(u['hits']),mean_pred=u['pred'],patch_pred=w['pred'],mean_video_hits=u['vtp'],patch_video_hits=w['vtp'],video_gt=u['vgt']))
    table(HERE/'transitions.csv',changes)
    table(HERE/'changes_by_category.csv',differences)
    write(HERE/'paired_counts.json',summary)
    print(summary)
    print('nonzero',[(x['deepstack'],x['label'],x['delta'])for x in differences if x['delta']])
if __name__=='__main__':main()

