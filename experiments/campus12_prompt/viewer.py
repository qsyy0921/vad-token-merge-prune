"""Generate a standalone UTF-8 review page. No HTTP server or external assets are required."""
from review import *
def read_csv(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    refs,rr,q=dataset()
    mapping=audit(refs,q,load(HERE/'identity_review.json'))
    per={(d['video'],d['method']):d for d in read_csv('per_video.csv') if d['scope']=='expanded103'}
    data=[]
    for v,x in rr.items():
        ref=refs[v]
        item=dict(v=v,gt=ref['labels'],actors=ref['actors'],exclude=ref['excluded'],dup=ref['duplicate'],k=x['kept'],t=x['visual'])
        for m in methods:
            ans=x['answers'][m]
            cls,aa,valid,ok=decode(ans)
            row=per.get((v,m),{})
            for a in aa:a.update(mark=mapping.get(key(v,a),'-'))
            item[m]=dict(pred=cls,people=aa,raw=ans['text'],valid=ok,tp=row.get('tp'),total=row.get('gt'),exact=row.get('object_exact'),cls=row.get('category_exact'))
        data.append(item)
    payload=dict(videos=data,summary=load(HERE/'summary.json')[:2],classes=labels)
    page=PAGE.replace('DATAHERE',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (HERE/'compare.html').write_text(page,encoding='utf-8')
PAGE=r'''<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>SemVID · 对象级异常检测</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
*{box-sizing:border-box}body{background:#f3f5f6;color:#132f39;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}main{max-width:1280px;margin:auto;padding:24px}h1{font-size:29px;line-height:1.2;margin:10px 0}h2,h3,p{margin:6px 0}h3{font-size:16px}header{color:#dff7f0;background:#143942}header main{padding-block:24px}header small{letter-spacing:2px}p,small{color:#527079}header p{color:#c6dce0}section,article,nav{border:1px solid #dfe7e9;border-radius:11px;background:white;padding:17px}section{margin-bottom:16px}.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:15px}.cols{display:grid;grid-template-columns:232px 1fr;gap:15px;align-items:start}nav{max-height:75vh;overflow:auto;position:sticky;top:12px;padding:8px}button,select,input{border:1px solid #c8d7db;background:white;color:#133841;border-radius:6px;font:inherit;padding:6px 9px;cursor:pointer;max-width:100%}button{display:block;width:100%;text-align:left;margin-bottom:3px;border-color:transparent;font:15px/1.5 monospace}button:hover,button.now{color:#fff;background:#076e65}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:16px}.stats{display:flex;gap:16px;flex-wrap:wrap}.stats b{font-size:23px;display:block}em{font-style:normal;display:inline-block;background:#dbf4eb;color:#006356;padding:2px 7px;border-radius:4px;margin:3px 3px 2px 0;font-size:13px}em.neg{background:#fff0df;color:#944617}.box{padding:10px 0;border-top:1px solid #e1ebee;margin:9px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f7;padding:8px;font-size:13px}summary{cursor:pointer;color:#0c6b68}article{min-width:0}nav button span{float:right}details{margin:8px 0}.nowrap{white-space:nowrap}@media(max-width:800px){.grid,.cols{grid-template-columns:1fr}nav{max-height:210px;position:static}main{padding:12px}}
</style><header><main><small>SHANGHAITECH CAMPUS　/　QWEN3-VL-8B</small><h1>SemVID 对象与动作复核</h1><p>107 段整片推理　·　12 类扩展标注覆盖 103 段　·　保留 10% PMV　·　两组共用相同视觉位置</p></main></header><main>
<div class="grid" id="overall"></div><section>两列均按 103 段计分。严格对象全对要求人物或车辆一一对应、行为集合完全匹配。对象动作 F1 按身份和行为配对计算。仅有可能与参考类别相交的条目进行 AI 身份复核，问号表示线索有歧义，严格口径不计命中。4 段未评分视频仅展示输出。徘徊是从 C-ShT 视频标签和原始对象轨迹扩展的类别。</section>
<div class="controls"><input id="keyword" placeholder="视频编号或对象关键词"><select id="cat"><option value="">所有参考类别</option></select><select id="type"><option value="">全部视频</option><option value="diff">两组命中数不同</option><option value="gap">类别全对但对象有误</option><option value="uncertain">有歧义的归因</option><option value="miss">两组均未命中</option><option value="unscored">未计分</option></select><span id="n"></span></div>
<div class="cols"><nav id="list"></nav><div id="focus"></div></div><script>
const data=DATAHERE;
const names=['SemVID · 关闭 DeepStack','SemVID · 启用 DeepStack'],keys=['semvid','semvid_ds'];
const el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(2)+'%',esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function pill(x,off=false){return '<em class="'+(off?'neg':'')+'">'+esc(x)+'</em>'}
const badges=x=>x.map(a=>pill(a)).join('');
el('overall').innerHTML=data.summary.map((a,i)=>'<section><h3>'+names[i]+'</h3><div class="stats">'+[['类别全对',pct(a.category_exact)],['对象全对',pct(a.object_exact)],['对象动作命中',a.id_hits+'/'+a.gt_pairs],['对象动作 F1',pct(a.id_F1)]].map(([k,v])=>'<div><b>'+v+'</b>'+k+'</div>').join('')+'</div></section>').join('');
data.classes.forEach(c=>el('cat').add(new Option(c,c)));
function draw(d){
document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('now',b.dataset.v===d.v));
let head='<section><h2>'+d.v+'　'+badges(d.gt)+'</h2><p>视觉位置 '+d.k+' / '+d.t+(d.dup?'　与 08_0058 内容重复':'')+'</p>'+(d.exclude?pill(d.exclude,true):'')+Object.entries(d.actors).map(([t,a])=>'<div class="box"><b>'+t+'</b>　'+badges(a.labels)+'　'+esc(a.desc)+'<p>'+esc(a.route)+'</p></div>').join('')+'</section>';
el('focus').innerHTML=head+'<div class="grid">'+keys.map((m,i)=>{let a=d[m];return '<article><h3>'+names[i]+'</h3>'+badges(a.pred)+(a.pred.length?'':pill('未报类别',true))+'<p>'+(d.exclude?'不计分':'对象动作命中 '+a.tp+' / '+a.total+'　'+(a.exact==='1'?'对象全对':'对象未全对'))+'</p>'+a.people.map(x=>'<div class="box">'+(d.exclude?'':pill(x.mark==='-'?'无确认匹配':x.mark,x.mark==='-'||x.mark.startsWith('?')))+badges(x.ls)+'<div><b>'+esc(x.desc)+'</b></div>'+esc(x.detail)+'<p>'+esc(x.why)+'</p></div>').join('')+'<details><summary>模型原始回答</summary><pre>'+esc(a.raw)+'</pre></details></article>'}).join('')+'</div>';
}
function refresh(){const cat=el('cat').value,k=el('keyword').value,kind=el('type').value;
let ds=data.videos.filter(d=>{let a=d.semvid,b=d.semvid_ds;return (!cat||d.gt.includes(cat))&&(!k||JSON.stringify(d).includes(k))&&(!kind||({diff:a.tp!==b.tp,gap:[a,b].some(x=>x.cls==='1'&&x.exact==='0'),miss:a.tp==='0'&&b.tp==='0',uncertain:[a,b].some(x=>x.people.some(p=>p.mark.startsWith('?'))),unscored:!!d.exclude})[kind])});
el('n').textContent=ds.length+' 段';el('list').innerHTML='';el('focus').innerHTML='';ds.forEach(d=>{const b=document.createElement('button');b.dataset.v=d.v;b.innerHTML=d.v+'<span>'+(d.exclude?'—':d.semvid.tp+' | '+d.semvid_ds.tp+' / '+d.semvid.total)+'</span>';b.onclick=()=>draw(d);el('list').appendChild(b)});if(ds.length)draw(ds[0]);}
for(let id of ['cat','type','keyword'])el(id).oninput=refresh;refresh();
</script></main></html>'''
if __name__=='__main__':main()
