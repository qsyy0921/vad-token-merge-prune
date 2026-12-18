"""Mask the method name during qualitative assessment and key each judgment to the prediction text."""
from reference import *
import hashlib,sys
labels="bicycle running skateboarding jumping car fighting motorcycle falling throwing stroller hand_truck".split()
short=dict(zip(labels,"骑跑板跳车斗摩倒抛婴货"))
methods=['mean','mean_ds','patch','patch_ds']
def brief(ls):return ''.join(short.get(c,c) for c in ls)
def check_labels(a):return isinstance(a,list) and all(isinstance(x,str) for x in a)
def decode(row):
    try:o=json.loads(row['text'])
    except ValueError:o=None
    if not (isinstance(o,dict) and check_labels(o.get('异常类别')) and isinstance(o.get('异常对象'),list)):return [],[],False,False
    cs=o['异常类别'];aas=o['异常对象']
    ok=set(o)=={'异常类别','异常对象'} and len(set(cs))==len(cs) and set(cs)<=set(labels)
    people=[]
    for a in aas:
        if not isinstance(a,dict) or not check_labels(a.get('异常类别')):
            ok=False;continue
        ls=a['异常类别']
        keys=['对象描述','异常原因','异常具体描述']
        if not all([set(a)==set(keys+['异常类别']),len(ls)>0,len(ls)==len(set(ls)),set(ls)<=set(labels),all(isinstance(a.get(k),str) and a.get(k).strip() for k in keys)]):ok=False
        people.append(dict(desc=str(a.get(keys[0],'')),why=str(a.get(keys[1],'')),detail=str(a.get(keys[2],'')),ls=sorted(set(ls))))
    ok=ok and set(cs)=={l for p in people for l in p['ls']}
    return sorted(set(cs)),people,True,ok
def key(v,a):
    return hashlib.sha256(json.dumps([v,a],ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:16]
def dataset():
    ref=load(HERE/'reference11.json')
    runs={f.stem:load(f) for f in sorted((HERE/'run').glob('??_????.json'))}
    q={}
    for v,r in runs.items():
        if not ref[v]['scored']:continue
        truth=set(ref[v]['labels'])
        d={}
        for m in methods:
            for a in decode(r['answers'][m])[1]:
                if truth.intersection(a['ls']):d[key(v,a)]=a
        if d:q[v]=dict(sorted(d.items()))
    return ref,runs,q
codes={'1':'P01','2':'P02','3':'P03','4':'P04','V':'B01','-':'-','a':'?P01','b':'?P02','c':'?P03','d':'?P04','v':'?B01'}
def audit(ref,q,book):
    result={}
    for v,b in book.items():
        assert list(q[v])==b['keys'] and len(b['keys'])==len(b['codes']),v
        for k,c in zip(b['keys'],b['codes']):
            assert c in codes.values()
            if c!='-':assert c.lstrip('?') in ref[v]['actors'],(v,c)
            result[k]=c
    return result
def main():
    ref,runs,q=dataset();bfile=HERE/'identity_review.json'
    book=load(bfile) if bfile.exists() else {}
    if sys.argv[1:2]==['mark']:
        for token in sys.argv[2:]:
            v,g=token.split('=')
            assert len(g)==len(q[v]),(v,len(g),len(q[v]))
            book[v]=dict(keys=list(q[v]),codes=[codes[c] for c in g])
        audit(ref,q,book);write(bfile,book)
    print('processed',len(runs),'reviewed',len(book),len(q),'left',sum(len(q[k]) for k in q if k not in book))
    if sys.argv[1:2]==['show']:
        vs=[v for v in q if v not in book][:int(sys.argv[2])] if not sys.argv[3:] else sys.argv[3:]
        for v in vs:
            print(v, len(q[v]))
            for t,r in ref[v]['actors'].items():
                print(t,brief(r['labels']),r['desc'],(r.get('route') or '')[:94])
            for i,a in enumerate(q[v].values()):
                print(i+1,brief(a['ls']),a['desc'],a['detail'].replace(a['desc'],'~'))
if __name__=='__main__':main()
