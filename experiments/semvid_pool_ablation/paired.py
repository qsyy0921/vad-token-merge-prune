"""Matched resampling over videos holding the identity review fixed."""
import csv
def read_csv(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
from reference import *
import numpy as np
def main():
    data=read_csv('per_video.csv');out=[]
    for scope in ['reviewed101','reviewed100']:
        rows={(a['video'],a['method']):a for a in data if a['scope']==scope}
        vs=sorted({v for v,m in rows});n=len(vs)
        assert n==int(scope[-3:])
        rng=np.random.default_rng(20261218)
        idx=rng.integers(0,n,size=(20000,n))
        fields='category_exact object_exact tp possible pred gt cap category_tp category_pred category_gt'.split()
        def stats(m):
            mat=np.array([[int(rows[v,m][k]) for k in fields] for v in vs],dtype=np.int32)
            vals=np.vstack([mat.sum(0),np.stack([mat[:,i][idx].sum(1) for i in range(len(fields))],axis=1)])
            c,o,t,p,pr,g,h,ct,cp,cg=vals.astype(float).T
            return dict(category_exact=c/n,object_exact=o/n,id_recall=t/g,id_F1=2*t/(pr+g),incl_F1=2*p/(pr+g),count_cap=h/g,category_F1=2*ct/(cp+cg))

        rec={m:stats(m)for m in ['mean','mean_ds','patch','patch_ds']}
        cases=[('mean','patch'),('mean_ds','patch_ds'),('mean','mean_ds'),('patch','patch_ds')]
        for x,y in cases:
            for k in rec[x]:
                a,b=rec[x][k],rec[y][k]
                d=b-a
                low,high=np.quantile(d[1:],[.025,.975])
                out.append(dict(scope=scope,control=x,treatment=y,metric=k,before=a[0],after=b[0],
                            delta_pp=100*d[0],lo95_pp=100*low,hi95_pp=100*high))
    table(HERE/'paired.csv',out)
    for r in out:
        if r['scope']=='reviewed101' and r['metric'] in ('id_F1','category_exact','object_exact','id_recall'):
            print(r['control'],r['treatment'],r['metric'],*[round(r[k],2) for k in ('delta_pp','lo95_pp','hi95_pp')])
if __name__=='__main__':main()
