"""Step 2. Exact A+B and A+C saved masks. A+D samples only from outside their union."""
from ablate import *
from fullrun import DEST as BASE
B=EX/'2_replace'
K=(101,202)
def indices_old(v,k,method):
    r=np.load(BASE/'videos'/v/f'{method}_{k}_indices.npy',allow_pickle=False)
    a=np.zeros((len(r)//k)*405,dtype=bool)
    a[r]=True
    assert np.all(a.reshape(-1,405).sum(1)==k)
    return a.reshape(-1,405)
def partition(v,k):
    s,n=[indices_old(v,k,p) for p in ['semantic','norm']]
    return s&n,s&~n,n&~s,~(s|n)
def filler(v,k,t,a,d,rep=0):
    assert np.all(~a|~d)
    f=a.copy()
    f[np.random.default_rng(seed('D',v,k,t,rep)).choice(np.flatnonzero(d),k-int(a.sum()),replace=False)]=True
    assert f.sum()==k and (~f|a|d).all()
    return f
def replace_video(v,k):
    a,b,c,d=partition(v,k)
    return np.stack([filler(v,k,t,aa,dd)for t,(aa,dd) in enumerate(zip(a,d))])
def read_csv(p):
    with open(p,encoding='utf-8-sig')as f:return list(csv.DictReader(f))
def check(d):
    groups=[]
    for v in sorted(d.group):
        for k in K:
            a,b,c,z=partition(v,k)
            assert np.all(a.astype(int)+b+c+z==1)
            assert np.all(z.sum(1)>=b.sum(1))
            assert np.all(b.sum(1)==c.sum(1))
            for t in range(len(a)):
                groups.append(dict(video=v,fold=d.group[v],t=t,k=k,A=int(a[t].sum()),B=int(b[t].sum()),
                                   C=int(c[t].sum()),D=int(z[t].sum())))
    table(B/'partition.csv',groups)
    assert len(groups)==6186
    print('partition complete',len(groups),flush=True)
@torch.no_grad()
def run_qa():
    assert (A/'check.json').exists()
    B.mkdir(parents=True,exist_ok=True)
    d=Campus()
    check(d)
    e=Engine()
    cases=defaultdict(list)
    for q in read_csv(A/'cause_rows.csv'):
        cases[d.key(q['id'])].append(q)
    results=[]
    for i,((v,ns),rr) in enumerate(cases.items()):
        x,z=e.encode(rescale(get_frames(v,ns),G),G)
        frames=read(BASE/'videos'/v/'full.json')['frame_indices']
        for r in rr:
            c=r['concept'];t=d.rows[r['id']]['time_group']
            assert frames[2*t:2*t+2]==list(ns)
            ctx=e.tokens(ASK[c],ns,d.meta[v]['fps'],G)
            base=e.margin(ctx,x,z).item()
            for k in K:
                a,b,cc,f=[arr[t]for arr in partition(v,k)]
                masks=[a|b,a|cc]+[filler(v,k,t,a,f,j)for j in range(3)]
                assert all(u.sum()==k for u in masks)
                scores=batch_margin(e,ctx,[(x,z,take) for take in masks])
                row=dict(video=v,fold=r['fold'],concept=c,id=r['id'],k=k,A=int(a.sum()),base=base,
                         AB=scores[0],AC=scores[1],AD=scores[2:].mean(),AD0=scores[2],AD1=scores[3],AD2=scores[4])
                results.append(row)
        if i%20==0:
            print('step2 pair',i,len(cases),flush=True)
            table(B/'qa_rows.csv',results)
    table(B/'qa_rows.csv',results)
    stats=[]
    for k in K:
        for c in [*d.questions,'all']:
            rows=[q for q in results if q['k']==k and (q['concept']==c or c=='all')]
            for p,q in [('AB','AD'),('AC','AD'),('AB','AC')]:
                by=defaultdict(list)
                for s in rows:by[s['video']].append(s[p]-s[q])
                stats.append(dict(k=k,concept=c,diff=p+'-'+q,pairs=len(rows),
                                   **delta_ci([np.mean(v) for v in by.values()],(k,c,p,q))))
    table(B/'qa.csv',stats)
    print('STEP2 QA DONE',len(results),flush=True)
if __name__=='__main__':run_qa()
