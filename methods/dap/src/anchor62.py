"""Sparse evidence for direction candidates. Unknown stays unlabelled.
These rough windows are NOT keypoint ground truth or new anomaly labels.
"""
from campus import *

def parts(b,coords):
    x,y,u,v=b
    a,t,c,d=coords
    return [x+(u-x)*a,y+(v-y)*t,x+(u-x)*c,y+(v-y)*d]
def point(b,s,r):
    x,y,u,v=b
    a,t=int(s[:2])/100,int(s[2:])/100
    dx=min(.38,r*(v-y)/(u-x))
    return parts(b,(max(0,a-dx),max(0,t-r),min(1,a+dx),min(1,t+r)))
def properties(d):
    concepts=read(D/'concepts62.json')
    assert len(concepts)==62 and len({q['id']for q in concepts})==62
    assert d.questions=={r['id']:r['question']for r in concepts if r['pilot']}
    return {q['id']:q for q in concepts}
def anchors(d):
    q=properties(d)
    a={k:[] for k in q if k not in d.questions}
    def emit(code,boxes,kind,cues=None):
        y=int(not code.startswith('-'));c=code.lstrip('-')
        assert c in a,code
        assert len(boxes)==2
        overlap(boxes,(27,15))
        cues=cues or boxes
        x1,y1,x2,y2=xyunion(boxes+cues)
        assert max(x2-x1,y2-y1)<=480,(idx,c)
        a[c].append(dict(c=c,id=idx,video=v,frames=ns,fold=d.group[v],y=y,boxes=boxes,cues=cues,kind=kind))
    def readlines(file):
        return [r.split()for r in (ROOT/'configs'/file).read_text('utf-8-sig').splitlines() if r.strip() and not r.startswith('#')]
    for i,row in enumerate(readlines('event_anchors.txt')):
        idx=f'e{i+1:03}'
        v,n,*ss=row
        ns=sample_time(d.meta[v])
        m=ns.index(int(n))
        assert m%2==0 and v in d.group,(v,n)
        ns=tuple(ns[m:m+2]);assert len(ns)==2
        coord=[]
        while ss and ss[0].isnumeric():coord.append(int(ss.pop(0)))
        assert len(coord) in (4,8)and ss
        b=[coord[:4],coord[-4:]]
        for c in ss:
            emit(c,b,'visual_pair_candidate')
        # Negative controls are other visible object types, not untagged regions.
        for c in set(ss)&set('O04 O05 O07 O08 O10 O11'.split()):
            for z in sorted(set('O04 O05 O06 O07 O08 O09 O10 O11'.split())-{c}):
                if '-'+z not in ss:emit('-'+z,b,'other_object')
        if 'O07'in ss:
            for z in ['R07','R08','R10']:emit('-'+z,b,'other_equipment')
        if 'R07'in ss:
            for z in ['R02','R04']:emit('-'+z,b,'other_equipment')
        # No implicit negative for a separated object from a held item.
    for row in readlines('body_anchors.txt'):
        idx,*points=row
        v,ns=d.key(idx)
        tags=points[4:]
        def region(c):
            return [f['boxes_xyxy'][c]for f in d.rows[idx]['frames']]
        p=region('O01')
        for c,s,r in zip(['P01','P03','P04','P07'],points[:4],[.093,.085,.063,.078]):
            if s!='-':emit(c,[point(b,s,r)for b in p],'coarse_landmark')
        for tag in tags:
            if tag in ['O02l','O02r']:
                b=region('O02')
                right=tag.endswith('r')
                for c,coords in [('P08',(.58,.40,1,1)),('P09',(.56,0,.94,.34))]:
                    x,y,u,t=coords
                    emit(c,[parts(z,coords if right else (1-u,y,1-x,t))for z in b],'bicycle_geometry_proxy')
                emit('-R04',p,'other_equipment',b)
                for z in ['O04','O05','O06','O07','O08','O09','O10','O11']:emit('-'+z,b,'bicycle_control')
            elif tag=='O03':
                emit('P11',region('O03'),'board_box_proxy')
                for z in ['R02','R03','R04','R07','R08','R10']:
                    emit('-'+z,p,'other_equipment')
            else:
                b=p
                if tag=='R02'and all('O02'in f['boxes_xyxy']for f in d.rows[idx]['frames']):
                    b=[xyunion([x,z])for x,z in zip(p,region('O02'))]
                emit(tag,b,'pose_or_relation_candidate')
        # Use interior of a different part, keeping this a weak localization control.
        for c in ['P01','P03','P04','P07','P08','P09','P10','P11','P12']:
            z='P05' if c in ('P01','P03','P04') else 'P02'
            if (idx,z) in d.screen and d.screen[idx,z]['label']=='1':
                boxes=[box_inner(b,.33)for b in region(z)]
                def intersects(s,t):
                    return min(s[2],t[2])>max(s[0],t[0]) and min(s[3],t[3])>max(s[1],t[1])
                if not any(r['id']==idx and r['y'] and any(intersects(s,t) for s in r['boxes'] for t in boxes) for r in a[c]):
                    emit('-'+c,boxes,'other_part_proxy')
    return a

def pick(rows,held,c,n):
    grouped=collections.defaultdict(list)
    for r in rows:
        if r['fold']!=held:grouped[r['video']].append(r)
    def priority(r):
        area=min((b[2]-b[0])*(b[3]-b[1])for b in r['boxes'])
        return (r['kind']=='visual_pair_candidate',area,r['id'])
    vids=sorted(grouped,key=lambda v:seed('extended',c,v))
    return [max(grouped[v],key=priority)for v in vids[:n]]
def calibrate(d,c,h,rr):
    groups=[pick([r for r in rr if r['y']==y],h,c,CFG['shots'])for y in (1,0)]
    n=min(map(len,groups))
    rows=groups[0][:n]+groups[1][:n]
    # For very sparse cases, top up with unlabelled contextual crops. The gradient
    # always differentiates yes-minus-no, never a hard label. No positive is imputed.
    if n<4:
        used={r['video']for r in rows}
        proxy={'R03':'O02','P10':'O02','R18':'O01','P11':'O03'}.get(c,'O01')
        pool=[dict(r,c=c,y=None,kind='unlabelled_context') for r in d.examples(proxy)
              if r['y']==1 and r['video']not in used]
        rows+=pick(pool,h,'background-'+proxy,12-len(rows))
    assert rows and all(r['fold']!=h for r in rows)
    return rows,'paired' if n>=4 else ('sparse_plus_context' if n else 'context_only')
