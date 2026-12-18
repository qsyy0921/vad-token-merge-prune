"""Portable diagnostics for steps 1 and 2."""
import csv,argparse
from collections import defaultdict,Counter
import numpy as np
from pathlib import Path
from whole_score import ROOT,read,table,write

def tab(p):
    with p.open(encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def diag(base):
    norm=base/'1_norm'
    cs=read(ROOT/'data/concepts.json')
    data=tab(norm/'readout.csv')
    fold=tab(norm/'by_fold.csv')
    hold=tab(norm/'cause_ci.csv')
    effects=tab(norm/'cause.csv')
    records=[]
    for item in cs:
        c=item['id']
        q={r['method']:r for r in data if r['concept']==c}
        row=dict(concept=c,zh=item['semantic_zh'],folds=len([r for r in fold if r['concept']==c and r['method']=='raw']))
        for m in ['raw','cos','norm','matched','random','other']:
            for f in ['auc','point','coverage']:row[m+'_'+f]=float(q[m][f])
        for m in ['matched','norm','other','cos']:row['auc_vs_'+m]=row['raw_auc']-row[m+'_auc']
        cause=next(r for r in effects if r['concept']==c)
        for m in ['raw','cos','norm','matched','random','other']:row['drop_'+m]=cause[m]
        for name in ['raw-matched','raw-other','raw-norm','cos-norm','raw-cos']:
            result=next(x for x in hold if x['concept']==c and x['diff']==name)
            for k in ['mean','lo','hi']:row[name+'_'+k]=float(result[k])
        row['n_qa']=int(cause['n']);records.append(row)
    table(norm/'overview.csv',records)
    macro=[]
    for m in ['raw','cos','norm','matched','random','other']:
        macro.append(dict(method=m,concepts=len(cs),**{k:float(np.mean([float(x[m+'_'+k])for x in records]))for k in ('auc','point','coverage')},
                          intervention_drop=np.mean([float(x['drop_'+m])for x in records])))
    table(norm/'macro.csv',macro)
    rel=[]
    for c in ['R01','R05','R06']:
        for m in ['raw','cos','norm','matched','random','other']:
            d=defaultdict(list)
            for r in tab(norm/'binding.csv'):
                if r['concept']==c and r['method'].rstrip('01234')==m:d[r['video']].append(float(r['win']))
            same=[r for r in tab(norm/'hard.csv') if r['concept']==c and r['method'].rstrip('01234')==m]
            if not d or not same:continue
            rel.append(dict(concept=c,method=m,binding_videos=len(d),target_wins=np.mean([np.mean(g) for g in d.values()]),
                        same_object_neg_videos=int(same[0]['negative_videos']),same_object_auc=np.mean([float(r['hard_auc']) for r in same])))
    table(norm/'relations.csv',rel)
    print('directions vs matched',sum(x['auc_vs_matched']>0 for x in records),'positive intervals',[x['concept']for x in records if x['raw-matched_lo']>0])
def sets(base):
    second=base/'2_replace'
    part=tab(second/'partition.csv')
    summary=[]
    for k in [101,202]:
        a=[r for r in part if int(r['k'])==k]
        assert len(a)==3093
        f=lambda key:float(np.mean([int(r[key])for r in a]))
        summary.append(dict(k=k,pairs=len(a),A=f('A'),B=f('B'),C=f('C'),D=f('D'),shared_fraction=f('A')/k,
                        jaccard=sum(int(r['A'])for r in a)/sum(405-int(r['D']) for r in a)))
    table(second/'overlap.csv',summary)
    print(summary)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--base',type=Path,default=ROOT/'outputs'/'next')
    args=parser.parse_args()
    diag(args.base);sets(args.base)
