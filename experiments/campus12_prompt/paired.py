"""Matched resampling over videos holding the identity review fixed."""
from viewer import read_csv
from reference import *
import numpy as np
def main():
    data=read_csv('per_video.csv');out=[]
    for scope in ['expanded103','unique102']:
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
        a=stats('semvid');b=stats('semvid_ds')
        for k in a:
            d=b[k]-a[k]
            low,high=np.quantile(d[1:],[.025,.975])
            out.append(dict(scope=scope,metric=k,semvid=a[k][0],semvid_ds=b[k][0],delta=d[0],lo95=low,hi95=high))
    table(HERE/'paired.csv',out)
    for x in out:
        print(x['scope'],x['metric'],*(round(x[k]*100,2)for k in ('delta','lo95','hi95')))
if __name__=='__main__':main()
