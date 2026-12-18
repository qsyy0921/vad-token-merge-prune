"""Generate a standalone UTF-8 review page. No HTTP server or external assets are required."""
from review import *
def read_csv(name):
    with (HERE/name).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def main():
    refs,rr,q=dataset()
    mapping=audit(refs,q,load(HERE/'identity_review.json'))
    per={(d['video'],d['method']):d for d in read_csv('per_video.csv') if d['scope']=='reviewed101'}
    import collections
    values=collections.defaultdict(list)
    for a in read_csv('group_scores.csv'):
        values[a['video']].append([int(a[k]) for k in ('frame0','frame1','mean_budget','patch_budget')])
    data=[]
    for v,x in rr.items():
        ref=refs[v]
        item=dict(v=v,gt=ref['labels'],actors=ref['actors'],exclude=('' if ref['scored'] else ref['excluded'] or '此片不计分'),dup=ref['duplicate'],k=x['kept'],t=x['visual'],overlap=x['overlap'],budget=values[v])
        for m in methods:
            ans=x['answers'][m]
            cls,aa,valid,ok=decode(ans)
            row=per.get((v,m),{})
            for a in aa:a.update(mark=mapping.get(key(v,a),'-'))
            item[m]=dict(pred=cls,people=aa,raw=ans['text'],valid=ok,tp=row.get('tp'),total=row.get('gt'),exact=row.get('object_exact'),cls=row.get('category_exact'))
        data.append(item)
    payload=dict(videos=data,summary=load(HERE/'summary.json')[:4],classes=labels,prompt=(HERE/'prompt.txt').read_text(encoding='utf8'),methods=methods)
    page=PAGE.replace('DATAHERE',json.dumps(payload,ensure_ascii=False).replace('</','<\\/'))
    (HERE/'compare.html').write_text(page,encoding='utf-8')
PAGE=r'''<!DOCTYPE html><html lang="zh"><meta charset="utf-8"><title>SemVID · 视觉平均池化对照</title>
<meta name="viewport" content="width=device-width, initial-scale=1"><style>
*{box-sizing:border-box}body{background:#f3f5f6;color:#132f39;font:15px/1.65 "Microsoft YaHei",sans-serif;margin:0}main{max-width:1280px;margin:auto;padding:24px}h1{font-size:29px;line-height:1.2;margin:10px 0}h2,h3,p{margin:6px 0}h3{font-size:16px}header{color:#dff7f0;background:#143942}header main{padding-block:24px}header small{letter-spacing:2px}p,small{color:#527079}header p{color:#c6dce0}section,article,nav{border:1px solid #dfe7e9;border-radius:11px;background:white;padding:17px}section{margin-bottom:16px}.grid{display:grid;grid-template-columns:repeat(2,1fr);gap:15px}.cols{display:grid;grid-template-columns:232px 1fr;gap:15px;align-items:start}nav{max-height:75vh;overflow:auto;position:sticky;top:12px;padding:8px}button,select,input{border:1px solid #c8d7db;background:white;color:#133841;border-radius:6px;font:inherit;padding:6px 9px;cursor:pointer;max-width:100%}button{display:block;width:100%;text-align:left;margin-bottom:3px;border-color:transparent;font:15px/1.5 monospace}button:hover,button.now{color:#fff;background:#076e65}.controls{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-bottom:16px}.stats{display:flex;gap:16px;flex-wrap:wrap}.stats b{font-size:23px;display:block}em{font-style:normal;display:inline-block;background:#dbf4eb;color:#006356;padding:2px 7px;border-radius:4px;margin:3px 3px 2px 0;font-size:13px}em.neg{background:#fff0df;color:#944617}.box{padding:10px 0;border-top:1px solid #e1ebee;margin:9px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f3f6f7;padding:8px;font-size:13px}summary{cursor:pointer;color:#0c6b68}article{min-width:0}nav button span{float:right}details{margin:8px 0}.nowrap{white-space:nowrap}@media(max-width:800px){.grid,.cols{grid-template-columns:1fr}nav{max-height:210px;position:static}main{padding:12px}}
</style><header><main><small>SHANGHAITECH CAMPUS　/　QWEN3-VL-8B</small><h1>SemVID 视觉平均池化对照</h1><p>107 段整片推理　·　11 类标注覆盖 101 段　·　保留 10% PMV　·　每段总预算相同</p></main></header><main>
<section>
<div class="controls" style="margin:0"><b>对照设置</b>
<select id="mode" aria-label="对照条件">
<option value="13">开启 DeepStack　平均池化 vs 逐位置匹配</option>
<option value="02">关闭 DeepStack　平均池化 vs 逐位置匹配</option>
<option value="01">平均池化　关闭 vs 开启 DeepStack</option>
<option value="23">逐位置匹配　关闭 vs 开启 DeepStack</option></select>
</div><p>仅改变时间组语义得分。每组的 405 个视觉向量先求均值再匹配，或分别匹配后对每个查询词元取最高分。两者均保留最高两个查询分数的均值。分段、运动与上下文仍使用原全局特征。</p>
<details><summary>查看完整的 11 类提示词</summary><pre id="prompt"></pre></details></section>
<div class="grid" id="overall"></div><section>两列均按 101 段计分。严格对象全对要求人物或车辆一一对应、行为集合完全匹配。对象动作 F1 按身份和行为配对计算。仅有可能与参考类别相交的条目进行 AI 身份复核，问号表示线索有歧义，严格口径不计命中。6 段未评分视频仅展示输出。左侧按两列次序显示命中数和真实配对总数。</section>
<div class="controls"><input id="keyword" placeholder="视频编号或对象关键词"><select id="cat"><option value="">所有参考类别</option></select><select id="type"><option value="">全部视频</option><option value="plus">右列命中更多</option><option value="minus">左列命中更多</option><option value="cats">两列类别预测不同</option><option value="diff">两组命中数不同</option><option value="gap">类别全对但对象有误</option><option value="uncertain">有歧义的归因</option><option value="miss">两组均未命中</option><option value="unscored">未计分</option></select><span id="n"></span></div>
<div class="cols"><nav id="list"></nav><div id="focus"></div></div><script>
const data=DATAHERE;
let names=[],keys=[],active=location.hash.slice(1);
const el=id=>document.getElementById(id), pct=x=>(100*x).toFixed(2)+'%',esc=x=>String(x??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function pill(x,off=false){return '<em class="'+(off?'neg':'')+'">'+esc(x)+'</em>'}
const badges=x=>x.map(a=>pill(a)).join('');
el('prompt').textContent=data.prompt;
function configure(){
 const ids=[...el('mode').value].map(Number);
 names=ids.map(i=>['平均池化 · DeepStack 关','平均池化 · DeepStack 开','逐位置匹配 · DeepStack 关','逐位置匹配 · DeepStack 开'][i]);
 keys=ids.map(i=>data.methods[i]);
 el('overall').innerHTML=ids.map(i=>data.summary[i]).map((a,i)=>'<section><h3>'+names[i]+'</h3><div class="stats">'+[['类别全对',pct(a.category_exact)],['对象全对',pct(a.object_exact)],['对象动作命中',a.id_hits+'/'+a.gt_pairs],['对象动作 F1',pct(a.id_F1)]].map(([k,v])=>'<div><b>'+v+'</b>'+k+'</div>').join('')+'</div></section>').join('');
}
configure();el('mode').onchange=()=>{configure();refresh()};
data.classes.forEach(c=>el('cat').add(new Option(c,c)));
function plot(d){
 const y=94/Math.max(...d.budget.flatMap(v=>v.slice(2)));
 const dx=810/d.budget.length;
 const lines=['#10776b','#d46e24'].map((color,k)=>'<polyline points="'+d.budget.map((v,i)=>((i+.5)*dx)+','+(100-y*v[k+2])).join(' ')+'" fill="none" stroke="'+color+'" stroke-width="2.4"/>').join('');
 const cols=d.budget.map((v,i)=>'<rect x="'+(i*dx)+'" y="0" width="'+dx+'" height="105" fill="transparent"><title>原帧 '+v[0]+'、'+v[1]+' 　平均池化 '+v[2]+' 　逐位置 '+v[3]+'</title></rect>').join('');
 return '<details><summary>每个双帧组保留的视觉 Token 数</summary><p><b style="color:#10776b">平均池化</b>　<b style="color:#be5a15">逐位置匹配</b>　按时间顺序排列，悬停可看原帧编号及数量</p><svg viewBox="0 0 810 105" width="100%" role="img" aria-label="双帧组预算"><path d="M0 100H810" stroke="#bfccd2"/>'+lines+cols+'</svg></details>';
}
function draw(d){active=d.v; location.replace('#'+d.v);
document.querySelectorAll('nav button').forEach(b=>b.classList.toggle('now',b.dataset.v===d.v));
let head='<section><h2>'+d.v+'　'+badges(d.gt)+'　<a style="font-size:14px;color:#076e65" target="_blank" rel="noopener" href="../../shanghaitech/testing/videos/'+d.v+'.mp4">打开本地原视频 ↗</a>'+'</h2><p>视觉位置 '+d.k+' / '+d.t+'　池化与逐位置匹配共用 '+d.overlap+' 个位置（'+pct(d.overlap/d.k)+'）'+(d.dup?'　与 08_0058 内容重复':'')+'</p>'+(d.exclude?pill(d.exclude,true):'')+plot(d)+Object.entries(d.actors).map(([t,a])=>'<div class="box"><b>'+t+'</b>　'+badges(a.labels)+'　'+esc(a.desc)+'<p>'+esc(a.route)+'</p></div>').join('')+'</section>';
el('focus').innerHTML=head+'<div class="grid">'+keys.map((m,i)=>{let a=d[m];return '<article><h3>'+names[i]+'</h3>'+badges(a.pred)+(a.pred.length?'':pill('未报类别',true))+'<p>'+(d.exclude?'不计分':(a.cls==='1'?'类别全对':'类别有误')+'　对象动作命中 '+a.tp+' / '+a.total+'　'+(a.exact==='1'?'对象全对':'对象未全对'))+'</p>'+a.people.map(x=>'<div class="box">'+(d.exclude?'':pill(x.mark==='-'?'无确认匹配':x.mark,x.mark==='-'||x.mark.startsWith('?')))+badges(x.ls)+'<div><b>'+esc(x.desc)+'</b></div>'+esc(x.detail)+'<p>'+esc(x.why)+'</p></div>').join('')+'<details><summary>模型原始回答</summary><pre>'+esc(a.raw)+'</pre></details></article>'}).join('')+'</div>';
}
function refresh(){const cat=el('cat').value,k=el('keyword').value,kind=el('type').value;
let ds=data.videos.filter(d=>{let a=d[keys[0]],b=d[keys[1]];return (!cat||d.gt.includes(cat))&&(!k||JSON.stringify([d.v,d.gt,d.actors,a,b]).includes(k))&&(!kind||({plus:+b.tp>+a.tp,minus:+b.tp<+a.tp,cats:a.pred.join()!==b.pred.join(),diff:a.tp!==b.tp,gap:[a,b].some(x=>x.cls==='1'&&x.exact==='0'),miss:a.tp==='0'&&b.tp==='0',uncertain:[a,b].some(x=>x.people.some(p=>p.mark.startsWith('?'))),unscored:!!d.exclude})[kind])});
el('n').textContent=ds.length+' 段';el('list').innerHTML='';el('focus').innerHTML='';ds.forEach(d=>{const b=document.createElement('button');b.dataset.v=d.v;b.innerHTML=d.v+'<span>'+(d.exclude?'—':d[keys[0]].tp+' | '+d[keys[1]].tp+' / '+d[keys[0]].total)+'</span>';b.onclick=()=>draw(d);el('list').appendChild(b)});if(ds.length){draw(ds.find(v=>v.v===active)||ds[0]);let n=el('list').querySelector('.now');if(n)el('list').scrollTop=Math.max(0,n.offsetTop-64)}else el('focus').innerHTML='<section>没有符合条件的视频，请调整筛选条件。</section>';}
for(let id of ['cat','type','keyword'])el(id).oninput=refresh;refresh();
</script></main></html>'''
if __name__=='__main__':main()
