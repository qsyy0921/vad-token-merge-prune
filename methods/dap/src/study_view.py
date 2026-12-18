"""Self-contained viewer for the completed follow-up including original masks and V5 answers."""
from study_score import *
from whole_view import csvrows
from whole_score import DEFAULT
from html import escape
import base64,json

def diagnostics(extra):
    one=extra/'1_norm';two=extra/'2_replace'
    a=csvrows(one/'overview.csv')
    lines=[]
    for q in a:
        vals=[float(q[m+'_auc']) for m in ['raw','cos','norm','matched','random','other']]
        lo,hi=float(q['raw-matched_lo']),float(q['raw-matched_hi'])
        sd='color:#006857;font-weight:bold' if lo>0 else ('color:#ae3d15' if hi<0 else '')
        lines.append('<tr><td>'+escape(q['concept']+' '+q['zh'])+'</td>'+''.join('<td style="background:rgba(29,156,126,'+
                f'{x*.20:.3f}">'+f'{x:.3f}</td>' for x in vals)+f'<td>{q["n_qa"]}</td><td style="{sd}">'+
                f'{float(q["raw-matched_mean"]):+.3f} [{lo:+.3f}, {hi:+.3f}]</td></tr>')
    h=['方向','原始','余弦','范数','范数匹配','随机方向','其他概念','干预样本','干预降幅之差 [95% 区间]']
    return ('<section><details><summary>第 1 步 · 12 个方向的区域 AUROC 与替换干预</summary><p class="muted">前六个分数列均为 AUROC。最后一列是原方向减去范数匹配对照的回答支持分数降幅，正数表示替换原方向选中的位置后降幅更大。未校正多重比较。</p><div class="scroller"><table><thead><tr>'+
             ''.join('<th>'+x+'</th>'for x in h)+'</tr></thead><tbody>'+''.join(lines)+'</tbody></table></div></details></section>')

def extra_tables(dest):
    def panel(label,caption,cols,rows):
        return '<section><details><summary>'+label+'</summary><p class="muted">'+caption+'</p><div class="scroller"><table><thead><tr>'+''.join('<th>'+s+'</th>'for s in cols)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+s+'</td>'for s in r)+'</tr>' for r in rows)+'</tbody></table></div></details></section>'
    if not (dest/'mask_analysis.csv').exists():return ''
    fmt=lambda v,nd=1:f'{float(v):.{nd}f}' if v!='' else '—'
    names=dict(semantic='语义 12',norm='范数',outside='A + D',mix75='混合 75∶25',mix50='混合 50∶50',
               mix25='混合 25∶75',near='人体邻域',extend='语义 62',uniform='等距',random='随机')
    rows=[]
    for r in csvrows(dest/'mask_analysis.csv'):
        rows.append([names[r['method'].split('_')[0]],r['k']]+[fmt(r[f])for f in ['A','B','C','D','new_vs_semantic','new_vs_norm']])
    out=panel('第 2、3 步 · 选中的位置来自哪里','以原始 12 方向和范数划分区域。下表显示每组 405 个位置中各区域的平均保留数。替换数表示同预算下与对应方案相比引入了多少新位置。', ['方案','总预算','A 共同','B 语义独有','C 范数独有','D 其余','相对语义替换','相对范数替换'],rows)
    if (dest/'evidence.csv').exists():
        data=csvrows(dest/'evidence.csv')
        rows=[]
        for q in sorted(data,key=lambda r:(r['scope']=='pilot',int(r['evaluable_folds']),r['id'])):
            tag='原始' if q['scope']=='pilot' else ('候选' if int(q['evaluable_folds']) else '缺少双侧证据')
            rows.append([q['id']+' '+escape(q['zh']),tag]+[q[f]for f in ['positive_videos','negative_videos','context_only_folds','evaluable_folds']]+[fmt(q[f],3) for f in ['raw_auc','norm_auc','matched_auc']])
        out+=panel('第 4 步 · 62 个方向的证据','正例、反例按不同视频计数。仅上下文表示某折没有成对校准样本。候选分数仅用校准和留出均有正反例的折计算。部分概念只有单个场景或近似区域，不能按分数高低认定其已被验证。', ['方向','来源','正例','反例','仅上下文折数','可计算折数','原始 AUROC','范数','范数匹配'],rows)
    return out

def build_all(base,extra,frames,stage):
    refs={v:q for v,q in read(base/'reference.json').items() if q['usable']}
    dest,rows,mapping=collect(base,extra,stage,refs)
    detail={(r['video'],r['method']):r for r in csvrows(dest/'per_video.csv')}
    summary=csvrows(dest/'summary.csv')
    methods=[r['method']for r in summary if r['subset']=='all']
    def reorder(name,key):
        items=[q for q in csvrows(dest/(name+'.csv')) if q[key]=='all']
        return sorted(items,key=lambda q:methods.index(q['method']))
    data=dict(methods=methods,labels=LABELS,summary=summary,perclass=reorder('per_class','subset'),
              coverage=reorder('coverage','action'),videos={},
              scene=csvrows(dest/'scene_paired.csv')if(dest/'scene_paired.csv').exists()else[])
    for v,ref in sorted(refs.items()):
        ns=rows[v,'full']['frame_indices']
        # Display only. The actor's representative frame never enters inference or token selection.
        targets={name:a['frame'] for name,a in ref['actors'].items()} or {'中段':ns[len(ns)//2]}
        times={}
        for name,target in targets.items():
            t=min(range(len(ns)),key=lambda j:abs(ns[j]-target))//2
            times.setdefault(t,[]).append(name)
        f=[frame for t in times for frame in ns[2*t:2*t+2]]
        labels=[' / '.join(names) for names in times.values() for _ in range(2)]
        images=[base64.b64encode((frames/v/f'{n:03d}.jpg').read_bytes()).decode() for n in f]
        outputs={}
        for m in methods:
            r=rows[v,m]
            cat,actors,valid,schema=decoded(r)
            for a in actors:a['match']=mapping.get(key(v,a),'-')
            mask=[]
            if m!='full':
                p=policy_file(base,extra,v,m)
                ids=np.load(p.with_name(p.stem+'_indices.npy'),allow_pickle=False)
                mask=[(ids[ids//405==t]%405).tolist() for t in times]
                assert all(len(x)==int(m.split('_')[1]) for x in mask)
            q=detail.get((v,m),{})
            outputs[m]=dict(labels=cat,actors=actors,valid=valid,ok=schema,exact=q.get('exact'),
                            kept=r['visual_kept'],total=r['visual_full'],strict=q.get('actor_strict'),
                            count=q.get('actor_gt'),grouped=q.get('exact_grouping'),mask=mask,raw=r['answer'])
        data['videos'][v]=dict(ref=ref,frames=f,pair_names=labels,images=images,answers=outputs)
    payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    src=(ROOT/'src/whole_view.html').read_text('utf8')
    def sub(old,new):
        nonlocal src
        assert old in src,old
        src=src.replace(old,new)
    sub('完整视频异常检测对照','PMV 语义与混合压缩对照')
    sub('12 个语义方向　·　每两帧独立选取','每两帧独立选取　·　同预算对照')
    sub('九种设置的检测表现',f'{len(methods)} 种设置的检测表现')
    if stage>=3:sub("$('mb').value='semantic_101'","$('mb').value='mix75_202'")
    sub('校园视频异常检测 · 逐片对照','DaP 与范数 · 校园视频异常检测')
    sub('人数上限只对齐每类人数。','整片对象全对还要求每个主体的全部行为合并正确且无额外对象。人数上限只对齐每类人数。')
    sub("['supp','未计分的 7 段']","")
    sub('all_methods_parseable','valid_common');sub('九种设置均可解析','全部设置均可解析')
    sub('multiple_people_or_vehicles','multiple');sub('single_actor','single')
    sub("semantic:'语义'","semantic:'语义 12',outside:'A + D',mix75:'混合 75∶25',mix50:'混合 50∶50',mix25:'混合 25∶75',near:'人体邻域',extend:'语义 62'")
    sub("+' '+(m.endsWith('101')", "+' · 保留 '+(m.endsWith('101')")
    sub('</header>','</header>'+diagnostics(extra)+extra_tables(dest))
    sub("'人数上限','预填充 / 秒'","'整片对象全对','人数上限','预填充 / 秒'")
    sub("td(r,'count_f1')","'<td>'+r.exact_grouping+' / '+r.n+'</td>'+td(r,'count_f1')")
    sub("['different','两侧匹配对象数不同']", "['group','右侧类别全对但对象或合并有误'],['different','两侧匹配对象数不同']")
    sub("||f==='different'","||f==='group'&&b.exact==='1'&&b.grouped==='0'||f==='different'")
    sub("以下两张表始终使用全部计分视频。类别列为 F1。", '以下两张表始终使用全部计分视频。类别单元格显示类别 F1 和严格对象 F1。')
    sub("fixed(x.category_f1)","fixed(x.category_f1)+' / '+fixed(x.strict_f1)")
    sub('<div id="compare"', '<p id="delta" class="muted"></p><div id="compare"')
    sub("let old=$('pick').value;let ids=", """let L=$('ma').value,R=$('mb').value;
 let hit=D.scene.find(t=>t.method===R&&t.reference===L&&t.metric==='strict_f1');
 let sign=1;
 if(!hit){hit=D.scene.find(t=>t.method===L&&t.reference===R&&t.metric==='strict_f1');sign=-1;}
 $('delta').textContent=hit?'全部 100 段的严格对象 F1 差值（右侧减左侧）　'+fixed(sign*hit.delta)+'　按 '+hit.scenes+' 个场景重抽样的 95% 区间为 ['+fixed(sign*(sign>0?hit.low:hit.high))+', '+fixed(sign*(sign>0?hit.high:hit.low))+']':'';
 let old=$('pick').value;let ids=""")
    sub('<p class="muted">点击方法名','<p class="muted">A 是语义与范数的交集，D 从两者均未选中的位置抽取。混合比例指补充预算中的语义与范数份额。人体邻域从 50∶50 混合方案中替换部分位置，优先保留躯干与腿附近的网格。62 方向包含未经充分验证的候选概念。</p><p class="muted">点击方法名')
    sub("rows=D.summary.filter(r=>r.subset===$('subset').value)","rows=D.summary.filter(r=>r.subset===$('subset').value&&(!$('budget').value||r.method==='full'||r.method.endsWith($('budget').value)))")
    sub('<select id="subset"','<select id="budget" aria-label="保留率"><option value="">全部预算</option><option value="101">保留 25%</option><option value="202">保留 50%</option></select><select id="subset"')
    sub("$('subset').onchange=summary;","$('subset').onchange=summary;$('budget').onchange=summary;")
    sub("type=\"checkbox\" checked>压暗未保留的网格</label>",'type="checkbox" checked>压暗未保留的网格</label><label><input type="checkbox" id="zones">按交集与独有位置着色</label>')
    sub('<div class="panel" id="ref">','<div id="legend" hidden><span class="chip">A　共同位置</span><span class="chip" style="background:#bcdcff;color:#195b91">B　语义独有</span><span class="chip warn">C　范数独有</span><span class="chip gray">D　其他</span></div><div class="panel" id="ref">')
    sub('for(let j=0;j<405;j++)if(!keep.has(j))ctx.fillRect(j%27*32,Math.floor(j/27)*32,32,32);',"""const kk=m.split('_').at(-1), f=Math.floor(i/2);
   const ss=new Set(v.answers['semantic_'+kk].mask[f]), nn=new Set(v.answers['norm_'+kk].mask[f]);
   for(let j=0;j<405;j++){
      if(!keep.has(j))ctx.fillStyle='rgba(5,17,27,.78)';
      else if($('zones').checked)ctx.fillStyle=ss.has(j)?(nn.has(j)?'rgba(40,211,161,.43)':'rgba(67,150,255,.57)'):(nn.has(j)?'rgba(252,112,36,.55)':'rgba(212,212,221,.5)');
      else continue;
      ctx.fillRect(j%27*32,Math.floor(j/27)*32,32,32);
   }""")
    sub("function show(){","function show(){ $('legend').hidden=!$('zones').checked||!$('mask').checked;")
    sub("['pick','fr','mask']","['pick','fr','mask','zones']")
    (extra/'compare.html').write_text(src.replace('/*DATA*/',payload),'utf8')
    print('Viewer',len(methods),len(data['videos']))
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--local',action='store_true')
    ap.add_argument('--frames',type=Path,default=Path(read(ROOT/'configs/default.json')['dataset'])/'testing'/'frames')
    ap.add_argument('--step',type=int,default=4)
    args=ap.parse_args()
    build_all(*paths(ROOT/'results' if args.local else None),args.frames,args.step)
