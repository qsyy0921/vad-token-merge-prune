"""在本目录运行 python -X utf8 validate.py 即可检查标注包及所引用原帧。"""
from pathlib import Path
import csv,hashlib,json
D=Path(__file__).resolve().parent
ROOT=D.parents[1]
def load(name):return json.loads((D/name).read_text('utf8'))
def lines(name):return [json.loads(line) for line in (D/name).read_text('utf8').splitlines() if line]
def table(name):
 with (D/name).open(encoding='utf-8-sig',newline='')as f:
  cr=csv.DictReader(f)
  data=list(cr)
  assert all(None not in r and None not in r.values()for r in data),name
  return data
def sign(a):return '?' if a is None else str(a)
def box(q):
 assert len(q)==4 and all(type(i)==int for i in q),q
 x,y,w,h=q
 assert 0<=x<w<=856 and 0<=y<h<=480,q
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 folds=load('folds.json')
 ids=folds['pilot_ids'];assert len(set(ids))==12
 vs={v['id']:v['held_out_fold'] for v in folds['membership']if v['usable']}
 assert len(vs)==100 and len(folds['membership'])==107
 for rnd in folds['rounds']:
  ev=set(rnd['evaluation_videos']);cal=set(rnd['calibration_pool'])
  assert ev=={v for v,h in vs.items()if h==rnd['held_out_fold']}
  assert not cal&ev and cal|ev==set(vs)
 rows=lines('annotations.jsonl')
 summary=load('summary.json')['total']
 pairs=table('candidate_pairs_labeled.csv')+table('supplement_pairs.csv')
 assert len(rows)==len(pairs)==summary['records'] and {r['video'] for r in rows}==set(vs)
 idx={r['id']:r for r in rows}
 assert len(idx)==len(rows)==len({(r['video'],r['subject'],r['time_group']) for r in rows})
 images=set();known=0;nb=0
 frames=table('frame_labels.csv')
 assert len(frames)==len(rows)*2
 for n,(r,z) in enumerate(zip(rows,pairs)):
  assert vs[r['video']]==r['fold']==z['复核组'] and r['id']==z['记录ID'] and z['对象ID']==r['subject'] and r['video']==z['视频编号']
  assert len(r['frames'])==2 and r['frames'][0]['frame']<r['frames'][1]['frame']
  for i,f in enumerate(r['frames']):
   t=frames[2*n+i];bb=f['boxes_xyxy'];l=f['labels']
   assert f['file']==f"test/frames/{r['video']}/{f['frame']:03d}.jpg"==t['file']
   assert t['id']==r['id'] and t['position']==str(i+1) and int(t['frame'])==f['frame']
   images.add(f['file'])
   assert list(l)==ids and all(y in (0,1,None)for y in l.values())
   assert all(sign(l[c])==t[c] for c in ids)
   assert set(bb)=={c for c in ids[:6]if l[c]==1}
   assert all(json.loads(t[c+'_xyxy'])==b for c,b in bb.items())
   for group in [bb,f['suggested_regions_xyxy'],f.get('fragments_xyxy',{})]:
    for b in group.values():box(b)
   nb+=len(bb);known+=sum(x is not None for x in l.values())
   assert (l['S01'],l['S02'])!=(1,1)
   for q,v in zip(ids[9:],['O02','O03','O03']):
    if l[q]==1:assert l[v]==1
   if l['R06']==1:assert l['P06']==1
  for c in ids:
   pair='/'.join(sign(f['labels'][c])for f in r['frames'])
   assert pair==r['pair_labels'][c]==next(z[x]for x in z if x.startswith(c+'_'))
  for c,t in r['screening'].items():
   assert r['pair_labels']['O01']=='1/1' and r['pair_labels'][c]==('1/1'if t=='positive'else'0/0')
 assert len(images)==summary['unique_images'] and known==summary['known'] and nb==summary['observed_boxes']
 original={}
 for line in (ROOT/'test/metadata/files.sha256').read_text('utf-8-sig').splitlines():
  key,filename=line.split('  ',1)
  if filename in images:original[filename]=key
 assert images==set(original)
 for f,s in original.items():assert digest(ROOT/f)==s,f
 bg=lines('background.jsonl');bindings=lines('binding_negatives.jsonl')
 for b in bg:
  r=idx[b['parent_id']];assert b['files']==[f['file']for f in r['frames']] and b['labels']==dict.fromkeys(ids[:6],0)
  box(b['box_xyxy'])
 for b in bindings:
  p=idx[b['person_id']];e=idx[b['equipment_source_id']]
  assert p['subject']!=e['subject'] and p['video']==e['video']==b['video'] and p['time_group']==e['time_group']==b['time_group']
  for n,f in enumerate(b['frames']):
   assert f['person_xyxy']==p['frames'][n]['boxes_xyxy']['O01'] and f['equipment_xyxy']==e['frames'][n]['boxes_xyxy'][b['equipment']]
 for name,size in [('background.csv',len(bg)),('binding_negatives.csv',len(bindings)),('fold_support.csv',36),('concept_counts.csv',72),('review_queue.csv',len(rows))]:
  assert len(table(name))==size,name
 sc=table('screened.csv')
 assert len(sc)==sum(len(r['screening']) for r in rows)
 for row in sc:
  r=idx[row['id']];c=row['concept']
  assert r['screening'][c]==row['type'] and r['pair_labels'][c]=='/'.join([row['label']]*2)
  for n in '12':box(json.loads(row['frame'+n+'_xyxy']))
 html=(D/'index.html').read_text('utf8')
 payload=json.loads(html.split('const DATA=',1)[1].split(';\nconst $=',1)[0])
 assert payload['rows']==rows and payload['bg']==bg and payload['bind']==bindings
 seal=D/'files.sha256'
 if seal.exists():
  for line in seal.read_text('utf8').splitlines():
   s,f=line.split('  ',1)
   assert digest(D/f)==s,f
 print('校验通过。人物帧对 %d，原帧 %d，明确判定 %d，目视框 %d，背景 %d，异人配对 %d。'%(len(rows),len(images),known,nb,len(bg),len(bindings)))
if __name__=='__main__':main()
