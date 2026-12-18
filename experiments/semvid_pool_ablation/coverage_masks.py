"""Post-hoc only. Map pixel centers to the selected 27x15 grid. Never affects selection."""
from reference import *
import numpy as np
import sys
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path(os.environ.get('CAMPUS_MASK_ROOT',HERE.parents[1]/'datasets/shanghaitech-capus/test/mask'))
ref=load(HERE/'reference11.json')
out=[]
# For a post-merger position use the same cell for its two input images.
# Count anomaly pixels over the unique sampled frames. Ignore the repeated padding image.
for p in sorted((HERE/'run').glob('??_????.json')):
    r=load(p); v=p.stem; ns=r['ns']
    fm=np.load(base/'test_frame_mask'/p.with_suffix('.npy').name,allow_pickle=False)
    pm=np.load(base/'test_pixel_mask'/p.with_suffix('.npy').name,allow_pickle=False,mmap_mode='r')
    n,h,w=pm.shape
    assert len(fm)==n and max(ns)+1==n and min(ns)==0
    T=len(ns)//2
    a=np.zeros((T,405),dtype=np.int64)
    flag=np.zeros(T,dtype=bool)
    mismatch=0
    for i,j in enumerate(ns):
        if i and j==ns[i-1]: continue
        flag[i//2]|=bool(fm[j])
        y,x=np.nonzero(pm[j])
        mismatch+=int(bool(len(x))!=bool(fm[j]))
        if len(x):
            idx=(((2*y+1)*15)//(2*h))*27+((2*x+1)*27)//(2*w)
            a[i//2]+=np.bincount(idx,minlength=405)
    row=dict(video=v,scored=int(ref[v]['scored']),frames=len(set(ns)),mismatch=mismatch,
        positive_groups=int(flag.sum()),groups=T,all_pixels=int(a.sum()),all_positive_positions=int(np.count_nonzero(a)),kept=r['kept'])
    with np.load(p.with_suffix('.npz'),allow_pickle=False) as z:
        for k in ('mean','patch'):
            ix=z[k+'_keep']
            hits=a.ravel()[ix]
            row[k+'_pixels']=int(hits.sum())
            row[k+'_positive_positions']=int(np.count_nonzero(hits))
            row[k+'_in_positive_group']=int(flag[ix//405].sum())
            row[k+'_covered_groups']=len(set((ix[hits>0]//405).tolist()))
            for role in ('context','object','motion'):
                coords=z[k+'_'+role]
                row[k+'_'+role+'_pixels']=int(a[coords[:,0],coords[:,1]].sum())
            assert row[k+'_pixels']==sum(row[k+'_'+u+'_pixels']for u in ('context','object','motion'))
    out.append(row)
table(HERE/'mask_coverage.csv',out)
scopes=[]
for scope in ('all','reviewed'):
    sub=[r for r in out if scope=='all' or r['scored']]
    cnt={k:sum(x[k] for x in sub)for k in out[0] if k not in ('video','scored')}
    for mode in ('mean','patch'):
        for qty,den in [('pixels','all_pixels'),('positive_positions','all_positive_positions'),('in_positive_group','kept')]:
            cnt[mode+'_'+qty+'_ratio']=cnt[mode+'_'+qty]/cnt[den]
    print(scope,len(sub),'mismatch',cnt['mismatch'],[(k,round(v*100,3)) for k,v in cnt.items() if k.endswith('_ratio')])
    scopes.append(dict(scope=scope,n=len(sub),**cnt))
write(HERE/'mask_summary.json',scopes)
