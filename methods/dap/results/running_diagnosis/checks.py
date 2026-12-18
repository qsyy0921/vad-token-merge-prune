"""Compute the miss decomposition, geometry of successive sampled frames and pairing checks."""
from audit import *
def main():
    clips=tab(dest/'running_clips.csv')
    subjects=tab(dest/'running_actors.csv')
    scores=tab(r/'whole/per_video.csv')
    full={q['video']:q for q in scores if q['method']=='full'}
    assert len(full)==100 and len(clips)==28 and len(subjects)==41
    runs={}
    for v,a in full.items():
        if 'running' not in a['gt_labels'].split('|'):continue
        assert a['valid']=='1'
        runs[v]='hit' if 'running'in a['pred_labels'].split('|')else ('other' if a['pred_labels'] else 'empty')
    rows=[]
    for u in clips:
        v=u['video']
        assert u['full']==u['semantic_202']
        rows.append(dict(group=runs[v],video=v,labels=full[v]['gt_labels'],predicted=full[v]['pred_labels'],
                  **{k:u[k]for k in ('n_runners','strict_full','multi_action','h_px','foot_cells','torso_px_s','torso_heights_s','active_pairs','pair_share','cue_auc')}))
    save('failure_groups',rows)
    for q in subjects:
        assert q['strict_full']==q['strict_semantic_202']
    assert sum(q['strict_full']=='0' and q['clip_full']=='1' for q in subjects)==6
    assert sum(q['strict_full']=='0' and q['clip_full']=='0' for q in subjects)==16
    masks=tab(dest/'foot_masks.csv')
    overlaps=[]
    for i,a in ann.items():
        if a['source_action']!='running'or 'P06'not in pos[i]:continue
        v=a['video']
        rec=dict(video=v,subject=a['subject'],id=i,group=runs[v],uncertain=int('含不确定项'in a['review_flags']),both_in=int(all(a['event_interval'][0]<=f['frame']<=a['event_interval'][1]for f in a['frames'])))
        for c in ['P06','P05','P02','O01']:
            if c not in pos[i]:
                rec[c+'_overlap']=rec[c+'_dist']=''
                continue
            b0,b1=pos[i][c]
            rec[c+'_overlap']=float(np.minimum(rectangle(b0),rectangle(b1)).sum())
            centers=(pos[i][c][:,2:]+pos[i][c][:,:2])/2
            rec[c+'_dist']=np.linalg.norm((centers[0]-centers[1])*np.array([27/856,15/480]))
        overlaps.append(rec)
    save('pair_geometry',overlaps)
    stats=[]
    for kind in ['hit','empty','other','miss','all']:
        subset=[x for x in rows if x['group']==kind or(kind=='miss' and x['group']!='hit')or kind=='all']
        ids={x['video'] for x in subset}
        agg=dict(group=kind,n=len(subset),runners=sum(int(q['n_runners'])for q in subset),only_running=sum(q['labels']=='running'for q in subset),
                 multi_action=sum(int(q['multi_action'])for q in subset))
        for field in ['h_px','foot_cells','torso_px_s','torso_heights_s','active_pairs','pair_share']:
            agg[field+'_median']=np.median([float(q[field])for q in subset])
        for field in ['semantic_202_area','joint_202_area']:
            agg[field+'_mean']=np.mean([np.mean([float(q[field]) for q in masks if q['video']==v])for v in sorted(ids)])
        for c in ['P06','P05','P02','O01']:
            z=[q for q in overlaps if q['video'] in ids and q[c+'_overlap']!='']
            agg[c+'_pairs']=len(z)
            agg[c+'_disjoint']=sum(q[c+'_overlap']<1e-8 for q in z)
            agg[c+'_median_move_cells']=np.median([q[c+'_dist']for q in z])
        stats.append(agg)
        print(kind,agg['n'],agg['runners'],agg['only_running'], *[round(agg[k],3)for k in ['h_px_median','foot_cells_median','torso_px_s_median','active_pairs_median','pair_share_median','semantic_202_area_mean','joint_202_area_mean','P06_disjoint','P06_pairs','P02_disjoint','P02_pairs','P02_median_move_cells']])
    save('failure_summary',stats)
    for c in ['P06','P05','P02','O01']:
        z=[q for q in overlaps if q[c+'_overlap']!=''and not q['uncertain'] and q['both_in']]
        print('cleaner subset',c,len(z),sum(q[c+'_overlap']<1e-8 for q in z),np.median([q[c+'_dist']for q in z]))
    p='videos/07_0049/link_joint_202'
    idx,w=[np.load(b/(x+p+'_indices.npy')) for x in ['','windows/w024_036/']]
    assert np.array_equal(idx[(idx>=24*405)&(idx<36*405)]-24*405,w)
    print('window matched',len(w))
    for v in ['01_0026','03_0033','05_0023','07_0049']:
        sub=[q for q in masks if q['video']==v]
        z=next(q for q in tab(dest/'four_clips.csv') if q['video']==v)
        assert abs(np.mean([float(x['joint_202_area'])for x in sub])-float(z['P06_covered']))<1.e-7
if __name__=='__main__':main()
