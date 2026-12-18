"""Join the existing evaluated V5 predictions to running subjects, without any refit."""
from audit import ann, pos, data, r, t, read, tab, save, np, defaultdict
def median(numbers):
    return np.median(numbers) if len(numbers) else np.nan
def prob(a,b):
    a=np.array(a);b=np.array(b)
    d=a[:,None]-b[None,:]
    d=d[np.isfinite(d)]
    return np.mean((d>0)+.5*(d==0)) if len(d) else np.nan
def main():
    whole=r/'whole'
    refs=read(whole/'reference.json')
    pr=tab(whole/'per_video.csv')
    actors=tab(whole/'actors.csv')
    methods=list(dict.fromkeys(q['method']for q in pr))
    vid={(q['video'],q['method']):int('running' in q['pred_labels'].split('|')) for q in pr}
    strict={(q['video'],q['match'],q['method']) for q in actors if 'running'in q['labels'].split('|')}
    events=[q for q in tab(data/'binding_events.csv') if q['label']=='running']
    counts=defaultdict(int)
    tc={q['video']:q for q in tab(t/'diagnostics/temporal_labels.csv')if q['label']=='running'}
    for q in tab(t/'diagnostics/events.csv'):
        if q['label']=='running' and q['video'] not in tc:
            assert q['pairs']==q['T']
            tc[q['video']]={'n':q['T'],'prevalence':1.0,'cue':''}
    for e in events:counts[e['video']]+=1
    cohort=[]
    for e in events:
        v=e['video'];s=e['subject']
        assert 'running'in refs[v]['actors'][s]['labels']
        ids=[i for i,a in ann.items() if a['video']==v and a['subject']==s and a['source_action']=='running' and 'O01'in pos[i]]
        info=read(whole/f'videos/{v}/full.json')
        fps=info['frames_fps']
        ns=np.array(info['frame_indices']).reshape(-1,2)
        active=np.sum(((ns>=int(e['start']))&(ns<=int(e['end']))).any(1))
        attributes=defaultdict(list)
        for i in ids:
            f1,f2=[z['frame']for z in ann[i]['frames']]
            assert f2>f1
            height=pos[i]['O01'][:,3]-pos[i]['O01'][:,1]
            attributes['h_px'].extend(height)
            if 'P06'in pos[i]:
                w=pos[i]['P06'];attributes['foot_cells'].extend(np.prod(w[:,2:]-w[:,:2],axis=1)*405/(856*480))
            if 'P02'in pos[i]:
                w=pos[i]['P02']; c=(w[:,:2]+w[:,2:])*.5
                speed=np.linalg.norm(c[1]-c[0])*fps/(f2-f1)
                attributes['torso_px_s'].append(speed)
                attributes['torso_heights_s'].append(speed/np.mean(height))
            if 'P05'in pos[i]:
                w=pos[i]['P05'];attributes['leg_width_ratio'].extend((w[:,2]-w[:,0])/height)
        cohort.append(dict(video=v,subject=s,scene=v[:2],n_runners=counts[v],multi_action=int(len(refs[v]['actors'][s]['labels'])>1),
           other_actions='|'.join(a for a in refs[v]['actors'][s]['labels'] if a!='running'),
           event_s=(int(e['end'])-int(e['start'])+1)/fps,n_pairs=active,pair_share=active/len(ns),
           annotated_pairs=len(ids),**{k:median(attributes[k]) for k in ['h_px','foot_cells','torso_px_s','torso_heights_s','leg_width_ratio']},
           cue_auc=tc.get(v,{}).get('cue',''),**{'clip_'+m:vid[v,m] for m in methods},**{'strict_'+m:int((v,s,m) in strict)for m in methods}))
    assert len(cohort)==41 and len(counts)==28
    save('running_actors',cohort)
    byvideo=[]
    for v in sorted(counts):
        rows=[q for q in cohort if q['video']==v]
        byvideo.append(dict(video=v,scene=v[:2],n_runners=len(rows),multi_action=max(q['multi_action'] for q in rows),
                            labels='|'.join(sorted(refs[v]['labels'])),**{k:np.nanmedian([q[k]for q in rows])for k in ['h_px','foot_cells','torso_px_s','torso_heights_s','leg_width_ratio']},
                            active_pairs=int(tc[v]['n']),pair_share= float(tc[v]['prevalence']),
                            cue_auc=tc.get(v,{}).get('cue',''),**{m:vid[v,m] for m in methods},
                            **{'strict_'+m:sum(q['strict_'+m]for q in rows)for m in methods}))
    save('running_clips',byvideo)
    for q in tab(whole/'per_class.csv'):
        if q['subset']=='all' and q['label']=='running':
            m=q['method']
            assert sum(z[m]for z in byvideo)==int(q['tp'])
            assert sum(z['strict_'+m]for z in byvideo)==int(q['actor_strict'])
    stats=[]
    for rows,key,unit in [(byvideo,'full','video'),(cohort,'strict_full','person')]:
        for metric in ['h_px','foot_cells','torso_px_s','torso_heights_s','leg_width_ratio','pair_share']+(['event_s']if unit=='person'else []):
            hit=[q[metric] for q in rows if q[key]and np.isfinite(q[metric])]
            miss=[q[metric] for q in rows if not q[key]and np.isfinite(q[metric])]
            comparisons=[(a[metric],b[metric])for a in rows for b in rows if a[key]and not b[key]and a['scene']==b['scene'] and a['video']!=b['video'] and np.isfinite(a[metric]+b[metric])]
            stats.append(dict(unit=unit,metric=metric,n_hit=len(hit),n_miss=len(miss),median_hit=median(hit),median_miss=median(miss),p_hit_larger=prob(hit,miss),
                        same_scene_pairs=len(comparisons),same_scene_p_hit_larger=np.mean([float(a>b)+.5*float(a==b)for a,b in comparisons])))
    save('running_summary',stats)
    print('complete',len(byvideo),len(cohort))
    print('video, runners, multi_action, full, strict_full, h_px, foot_cells, torso_px_s, torso_heights_s')
    for z in byvideo:print(z['video'],*[round(float(z[k]),2)for k in ['n_runners','multi_action','full','strict_full','h_px','foot_cells','torso_px_s','torso_heights_s']])
if __name__=='__main__':main()
