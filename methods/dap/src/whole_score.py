"""Audit V5 full-video inference, freeze review items, and score scene-held-out predictions."""
import argparse, csv, hashlib, json, os
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'outputs'/'main'/'whole'
DATA=ROOT/'data'
PILOT={'08_0077','08_0080','07_0048','08_0044'}
METHODS=['full']+[s+'_'+str(k) for k in (101,202) for s in ('semantic','uniform','random','norm')]
LABELS='bicycle running skateboarding jumping car fighting motorcycle falling throwing stroller hand_truck'.split()
V5='100fa4767e027d052b206f9f332975a593470ac4894ce9ffa7151dd73ae14cc2'
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def jl(p):return [json.loads(s) for s in Path(p).read_text('utf-8-sig').splitlines() if s.strip()]
def write(p,r):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf8')
def table(p,rows):
    if not rows:return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def reference(gt):
    refs={r['id']:{'usable':r['usable'],'reason':r.get('omit_reason',''),'fold':r['held_out_fold'],
                   'sha256':r['sha256'],'actors':{},'labels':[]} for r in read(DATA/'folds.json')['membership']}
    classes=read(gt/'by_video.json')
    assert set(refs)==set(classes)
    for v,r in refs.items():
        assert classes[v] is not None or not r['usable']
        r['labels']=classes[v] or []
    for a in jl(gt/'objects.jsonl'):
        v=a['视频编号'];target=a['对象ID']
        refs[v]['actors'][target]=dict(desc=a['识别描述'],clothes=a['穿着外貌'],route=a['轨迹'],equipment=a['关联物'],
             frame=a['代表帧'],labels=[])
    for a in jl(gt/'subject_actions.jsonl'):
        refs[a['视频']]['actors'][a['主体']]['labels'].append(a['类别'])
    for v,r in refs.items():
        assert set(r['labels'])=={x for a in r['actors'].values() for x in a['labels']}
        assert set(r['labels'])<=set(LABELS)
    good=[r for r in refs.values() if r['usable']]
    assert len(good)==100 and len(set(r['sha256'] for r in good))==100
    assert sum(len(r['actors']) for r in good)==145
    assert sum(len(r['labels']) for r in good)==121
    assert sum(len(a['labels']) for r in good for a in r['actors'].values())==156
    return refs

def decoded(row):
    # Retain raw responses on any failure. Never derive a category from unparseable prose.
    try:o=json.loads(row['answer'])
    except ValueError:o=None
    def labels(z):return isinstance(z,list) and all(isinstance(x,str) for x in z)
    valid=isinstance(o,dict) and labels(o.get('异常类别')) and isinstance(o.get('异常对象'),list)
    if not valid:return [],[],False,False
    cats=o['异常类别'];aa=o['异常对象']
    actors=[];schema=len(set(cats))==len(cats) and set(cats)<=set(LABELS) and set(o)=={'异常类别','异常对象'}
    for a in aa:
        if not isinstance(a,dict) or not labels(a.get('异常类别')):
            schema=False
            continue
        ac=a['异常类别']
        keys=['对象描述','异常原因','异常具体描述']
        schema=bool(schema and set(a)==set(keys+['异常类别']) and ac and len(set(ac))==len(ac)
                    and all(isinstance(a.get(k),str) and a[k].strip() for k in keys))
        actors.append(dict(labels=sorted(set(ac)),desc=str(a.get('对象描述','')),
                         detail=str(a.get('异常具体描述','')),reason=str(a.get('异常原因',''))))
    schema=schema and set(cats)=={x for a in actors for x in a['labels']}
    return cats,actors,valid,schema

def key(v,a):
    # Merge exactly repeated identity evidence, not predictions. Count all reported entries.
    return hashlib.sha256(json.dumps([v,a['desc'],a['detail'],a['labels']],ensure_ascii=False).encode()).hexdigest()[:14]

def load(base,refs,complete=True):
    rows={}
    for v,r in refs.items():
        path=base/'videos'/v
        if complete:assert {a.stem for a in path.glob('*.json')}==set(METHODS),v
        for m in METHODS:
            f=path/(m+'.json')
            if f.exists():rows[v,m]=read(f)
    return rows

def packets(refs,rows):
    items=defaultdict(dict)
    for (v,m),row in rows.items():
        r=refs[v]
        if not r['usable']:continue
        for a in decoded(row)[1]:
            if not set(a['labels']).intersection(r['labels']):continue
            ident={k:a[k] for k in ('desc','detail','labels')}
            code=key(v,a)
            assert items[v].setdefault(code,ident)==ident
    return {v:dict(sorted(items[v].items())) for v,r in sorted(refs.items()) if r['usable']
            and all((v,m) in rows for m in METHODS)}

def mark_codes(refs,items,codebook):
    marked={}
    for v,choices in items.items():
        if v not in codebook and not choices:continue
        z=codebook[v]
        assert list(choices)==z['keys'],('review mismatch',v)
        assert len(z['codes'])==len(choices),v
        for (item,a),t in zip(choices.items(),z['codes']):
            if t!='-':
                target=t.lstrip('?')
                assert target in refs[v]['actors'],(v,t)
                assert set(refs[v]['actors'][target]['labels'])&set(a['labels']),(v,t,a)
            marked[item]=t
    return marked

def audit(base,refs,rows):
    counts=Counter()
    byscene={v[:2]:r['fold'] for v,r in refs.items() if r['usable']}
    combos=Counter()
    for (v,m),r in rows.items():
        base_row=rows[v,'full']
        assert r['video']==v and r['policy']==m.split('_')[0] and r['v5_hash']==V5
        assert r['fold']==byscene.get(v[:2],'B')
        assert r['frame_indices']==base_row['frame_indices'] and r['grid']==[27,15]
        assert r['frames_fps']==base_row['frames_fps']
        try:raw=json.loads(r['answer'])
        except ValueError:raw=None
        assert r['parsed']==raw
        assert len(r['frame_indices'])%2==0 and r['frame_indices'][0]==0
        assert np.all(np.diff(r['frame_indices'])>=0)
        pairs=len(r['frame_indices'])//2
        k=405 if m=='full' else int(m.split('_')[1])
        assert r['visual_full']==pairs*405 and r['visual_kept']==pairs*k
        assert abs(r['retention']-k/405)<1e-9 and 0<=r['n_generated']<=512
        assert r['prompt_tokens']==base_row['prompt_tokens']-pairs*(405-k)
        counts['inferences']+=1
        if m!='full':
            pos=np.load(base/'videos'/v/(m+'_indices.npy'),allow_pickle=False)
            assert len(pos)==pairs*k and pos[0]>=0 and pos[-1]<pairs*405 and (np.diff(pos)>0).all()
            assert np.all(np.bincount(pos//405,minlength=pairs)==k)
            counts['index_checks']+=1
        cats,act,valid,schema=decoded(r)
        counts['json_valid']+=int(valid);counts['schema_consistent']+=int(schema)
        counts['eos']+=int(r['stop'])
        if m=='full':
            counts['original_visual']+=r['visual_full']
            counts['videos']+=1
            counts['evaluated']+=int(refs[v]['usable'])
        combos[(v,r['v5_hash'])]+=1
    assert len(combos)==107 and set(combos.values())=={9}
    assert counts['inferences']==963 and counts['index_checks']==856
    if (base/'prompt_v5.txt').exists():assert sha(base/'prompt_v5.txt')==V5
    if (base/'sampling.json').exists():
        sam=read(base/'sampling.json')
        assert sam['first_last'] and len(sam['stats'])==len(refs)==107
        for s in sam['stats']:
            q=rows[s['video'],'full']
            raw=s['source_frames']
            assert q['frames_fps']==s['source_fps']
            want=np.rint(np.linspace(0,raw-1,int(raw/s['source_fps']*4))).astype(int).tolist()
            assert len(want)==s['sampled'] and s['padded']==len(want)%2
            assert q['frame_indices']==want+want[-1:]*s['padded']
            counts['sample_checks']+=1
    return dict(counts)

def det(v,m,r,ref,marks,records):
    cats,actors,valid,ok=decoded(r)
    truth=set(ref['labels']);pred=set(cats)
    gt={(t,c) for t,a in ref['actors'].items() for c in a['labels']}
    certain=set();possible=set();whole=set();multi=set()
    expected_multi={t for t,a in ref['actors'].items() if len(a['labels'])>1}
    num=Counter(c for a in actors for c in a['labels'])
    upper=Counter(c for t,c in gt)&num
    for i,a in enumerate(actors):
        code=key(v,a)
        match=marks.get(code,'-')
        t=match.lstrip('?')
        ac=set(a['labels'])
        if match==t and t in ref['actors'] and ac==set(ref['actors'][t]['labels']):
            whole.add(t)
            if t in expected_multi:multi.add(t)
        for c in ac:
            if (t,c) in gt:
                possible.add((t,c))
                if not match.startswith('?'):certain.add((t,c))
        records.append(dict(video=v,method=m,entry=i+1,id=code,match=match,labels='|'.join(a['labels']),
                       predicted=a['desc'],detail=a['detail'],reason=a['reason'],reference=ref['actors'].get(t,{}).get('desc','')))
    assert len(certain)<=len(possible)<=sum(upper.values())
    classes={}
    for c in LABELS:
        classes[c]=dict(gt=int(c in truth),pred=int(c in pred),tp=int(c in truth and c in pred),
             actor_gt=sum(k==c for t,k in gt),actor_pred=num[c],actor_strict=sum(k==c for t,k in certain),
             actor_inclusive=sum(k==c for t,k in possible),count_tp=upper[c])
    z=dict(video=v,method=m,fold=r['fold'],valid=int(valid),schema_ok=int(ok),eos=int(r['stop']),
          gt_labels='|'.join(sorted(truth)),pred_labels='|'.join(sorted(pred)),exact=int(valid and pred==truth),
          gt=len(truth),pred=len(pred),tp=len(truth&pred),fp=len(pred-truth),fn=len(truth-pred),
          actors=len(ref['actors']),actor_gt=len(gt),actor_pred=sum(num.values()),actor_strict=len(certain),
          actor_inclusive=len(possible),count_tp=sum(upper.values()),
          exact_subject_actions=int(valid and len(certain)==len(gt)==sum(num.values())),
          predicted_entries=len(actors),whole_actors=len(whole),multi_actors=len(expected_multi),whole_multi=len(multi),
          exact_grouping=int(ok and len(whole)==len(actors)==len(ref['actors'])),
          visual_full=r['visual_full'],visual_kept=r['visual_kept'],prompt_tokens=r['prompt_tokens'],
          output_tokens=r['n_generated'],prefill_s=r['prefill_s'],encoder_s=r['encoder_s'],selection_s=r['selection_s'])
    return z,classes

def div(n,d):return n/d if d else 0.
def metrics(rows):
    su=lambda k:sum(r[k] for r in rows)
    out=dict(n=len(rows))
    for k in ('gt','pred','tp','actor_gt','actor_pred','actor_strict','actor_inclusive','count_tp'):out[k]=su(k)
    for key,hit,den1,den2 in [('category','tp','pred','gt'),('strict','actor_strict','actor_pred','actor_gt'),
                              ('inclusive','actor_inclusive','actor_pred','actor_gt'),('count','count_tp','actor_pred','actor_gt')]:
        out[key+'_p']=div(out[hit],out[den1])
        out[key+'_r']=div(out[hit],out[den2])
        out[key+'_f1']=div(2*out[hit],out[den1]+out[den2])
    return out

def aggregate(subset,vs,zs,cls,summary,perclass):
    for m in METHODS:
        zz=[zs[v,m] for v in vs]
        scores=metrics(zz)
        cc=[]
        for c in LABELS:
            q=metrics([cls[v,m][c] for v in vs])
            perclass.append(dict(subset=subset,method=m,label=c,**q))
            cc.append(q)
        su=lambda k:sum(t[k] for t in zz)
        means={k+'_mean':su(k)/len(zz) for k in ('output_tokens','prefill_s','encoder_s','selection_s')}
        summary.append(dict(subset=subset,method=m,**scores,
            exact=su('exact'),exact_subject_actions=su('exact_subject_actions'),valid=su('valid'),schema_ok=su('schema_ok'),eos=su('eos'),
            whole_actor_f1=div(2*su('whole_actors'),su('actors')+su('predicted_entries')),
            actors=su('actors'),predicted_entries=su('predicted_entries'),whole_actors=su('whole_actors'),
            multi_actors=su('multi_actors'),whole_multi=su('whole_multi'),exact_grouping=su('exact_grouping'),
            category_macro_f1=np.mean([q['category_f1'] for q in cc if q['gt']]),
            strict_macro_f1=np.mean([q['strict_f1'] for q in cc if q['actor_gt']]),
            visual_full=su('visual_full'),visual_kept=su('visual_kept'),prompt_tokens=su('prompt_tokens'),**means))

def paired(vs,zs,reps=10000):
    rng=np.random.default_rng(61127)
    ix=rng.integers(len(vs),size=(reps,len(vs)))
    cache={}
    for m in METHODS:
        a=lambda k:np.array([zs[v,m][k] for v in vs])
        for score,hit,den in [('category_f1',a('tp')*2,a('gt')+a('pred')),
            ('strict_f1',a('actor_strict')*2,a('actor_gt')+a('actor_pred')),
            ('inclusive_f1',a('actor_inclusive')*2,a('actor_gt')+a('actor_pred')),
            ('count_f1',a('count_tp')*2,a('actor_gt')+a('actor_pred')),('exact',a('exact'),np.ones(len(vs)))]:
            cache[m,score]=(hit.sum()/den.sum(),hit[ix].sum(1)/den[ix].sum(1),hit/den)
    out=[]
    for k in ('101','202'):
        m='semantic_'+k
        for alt in ['full','uniform_'+k,'random_'+k,'norm_'+k]+(['semantic_101'] if k=='202' else []):
            for score in ('category_f1','strict_f1','inclusive_f1','count_f1','exact'):
                a,b,s=cache[m,score];x,y,t=cache[alt,score]
                lo,hi=np.quantile(b-y,[.025,.975])
                out.append(dict(method=m,reference=alt,metric=score,delta=a-x,low=lo,high=hi,
                     video_wins=int(sum(s>t)),ties=int(sum(s==t)),video_losses=int(sum(s<t))))
    return out

def transitions(vs,zs,cls):
    out=[]
    for m in METHODS[1:]:
        for c in ['all']+LABELS:
            both=lost=gain=miss=0;oldfp=newfp=0
            for v in vs:
                for label in (LABELS if c=='all' else [c]):
                    a,b=cls[v,'full'][label],cls[v,m][label]
                    if a['gt']:
                        both+=int(a['tp'] and b['tp'])
                        lost+=int(a['tp'] and not b['tp'])
                        gain+=int(b['tp'] and not a['tp'])
                        miss+=int(not b['tp'] and not a['tp'])
                    else:
                        oldfp+=a['pred'];newfp+=b['pred']
            if c=='all':assert both+lost+gain+miss==121
            out.append(dict(method=m,label=c,both_detected=both,lost_after_compression=lost,
                         gained_after_compression=gain,both_missed=miss,baseline_fp=oldfp,compressed_fp=newfp))
    return out

def score(base,refs,rows,marks):
    zs={};cls={};summary=[];perclass=[];records=[];supp=[]
    vs=sorted(v for v,r in refs.items() if r['usable'])
    for (v,m),r in rows.items():
        ref=refs[v]
        if not ref['usable']:
            cats,_,valid,_=decoded(r)
            supp.append(dict(video=v,method=m,reason=ref['reason'],labels='|'.join(cats),valid=int(valid),visual_kept=r['visual_kept']))
            continue
        zs[v,m],cls[v,m]=det(v,m,r,ref,marks,records)
    subsets={'all':vs,'new96':[v for v in vs if v not in PILOT],
             'all_methods_parseable':[v for v in vs if all(zs[v,m]['valid'] for m in METHODS)],
             'multiple_people_or_vehicles':[v for v in vs if len(refs[v]['actors'])>1],
             'single_actor':[v for v in vs if len(refs[v]['actors'])==1],
             **{fold:[v for v in vs if refs[v]['fold']==fold] for fold in 'ABC'}}
    for name,sub in subsets.items():aggregate(name,sub,zs,cls,summary,perclass)
    table(base/'per_video.csv',list(zs.values()))
    table(base/'actors.csv',records)
    table(base/'summary.csv',summary)
    table(base/'per_class.csv',perclass)
    table(base/'paired.csv',paired(vs,zs))
    table(base/'transitions.csv',transitions(vs,zs,cls))
    table(base/'supplement.csv',supp)
    for s in summary[:9]:
        print(s['method'],s['n'],s['valid'],s['exact'],*[round(s[k],4) for k in ('category_f1','category_macro_f1','strict_f1','inclusive_f1','count_f1','prefill_s_mean')])

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,default=DEFAULT)
    ap.add_argument('--gt',type=Path)
    ap.add_argument('--packets',action='store_true')
    args=ap.parse_args()
    base=args.base;base.mkdir(parents=True,exist_ok=True)
    if args.gt or not (base/'reference.json').exists():
        gt=args.gt or Path(read(ROOT/'configs/default.json')['dataset'])/'testing'/'ground_truth'
        write(base/'reference.json',reference(gt))
    refs=read(base/'reference.json')
    rows=load(base,refs,not args.packets)
    items=packets(refs,rows)
    if args.packets:
        print('completed rows',len(rows),'complete eligible videos',len(items),'unique actor candidates',sum(map(len,items.values())))
        return
    checks=audit(base,refs,rows)
    marks=mark_codes(refs,items,read(base/'identity_review.json'))
    checks['reviewed_unique']=len(marks)
    score(base,refs,rows,marks)
    write(base/'audit.json',checks)
    print(checks)

if __name__=='__main__':main()
