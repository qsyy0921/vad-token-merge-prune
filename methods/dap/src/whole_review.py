"""Review exact IDs without method names. Save per-video hashes so stale judgments cannot be reused."""
from whole_score import *

SHORT={'P01':'1','P02':'2','P03':'3','P04':'4','B01':'V','?P01':'a','?P02':'b','?P03':'c','?P04':'d','?B01':'v','-':'-'}
CODES={v:k for k,v in SHORT.items()}
LABEL=dict(zip(LABELS,'骑跑板跳车斗摩倒抛婴货'))

def brief(labels):
    return ''.join(LABEL.get(c,c) for c in labels)

def render(refs,items,vs):
    for v in vs:
        q=items[v]; print(v,len(q))
        for t,a in refs[v]['actors'].items():
            vehicle=' '.join((a.get('equipment') or {}).values())
            clothes=a.get('clothes') or {}
            desc='，'.join(str(clothes.get(x) or '') for x in ('上身','下身','携带物')).strip('，')
            print(t,brief(a['labels']),desc or a['desc'],a['route'] or '',vehicle)
        for idx,a in enumerate(q.values(),1):
            print(idx,brief(a['labels']),a['desc'],a['detail'].replace(a['desc'],'~'))

def submit(refs,items,book,grades):
    for v,text in grades.items():
        assert v in items
        codes=[CODES[c] for c in text if c!=' ']
        assert len(codes)==len(items[v]),(v,len(codes),len(items[v]))
        book[v]=dict(keys=list(items[v]),codes=codes)
        mark_codes(refs,{v:items[v]},book)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--base',type=Path,default=DEFAULT)
    ap.add_argument('--limit',type=int,default=6)
    ap.add_argument('--videos',nargs='+')
    ap.add_argument('--grade',nargs='+',help='example 01_0014=1a-')
    args=ap.parse_args()
    base=args.base
    refs=read(base/'reference.json')
    items=packets(refs,load(base,refs,False))
    path=base/'identity_review.json'
    book=read(path) if path.exists() else {}
    if args.grade:
        grades=dict(s.split('=',1) for s in args.grade)
        submit(refs,items,book,grades)
        write(path,book)
    todo=[v for v in items if v not in book and items[v]]
    print('videos ready',len(items),'reviewed',len(items)-len(todo),'awaiting review',len(todo))
    if args.videos or not args.grade:render(refs,items,args.videos or todo[:args.limit])
if __name__=='__main__':main()
