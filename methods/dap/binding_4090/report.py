from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import bind_score as b,whole_score as w
from bind_core import MULTI,regions
from bind_local import tab
from collections import defaultdict,Counter
import numpy as np
local='--local' in sys.argv
base,extra=b.paths(ROOT/'results' if local else None)
dest=b.LOCAL/'gpu' if local else b.STORE

def txttable(head,rows):
    rep=lambda row:'| '+' | '.join(str(x)for x in row)+' |'
    return '\n'.join([rep(head),rep(['---']*len(head)),*(rep(r) for r in rows)])
def fmt(a,n=1):return f'{100*float(a):.{n}f}%'
def fx(a):return f'{float(a):+.3f}'
def diff(a,b):return f'{100*(float(a)-float(b)):+.1f}'
def cid(q):
    return f"[{100*float(q['low']):+.1f}, {100*float(q['high']):+.1f}]"
def by(file,k='method'):return {r[k]:r for r in tab(dest/file)}
def make():
    audit=w.read(dest/'analysis/audit.json')
    S=by('whole_summary.csv')
    C={r['method']:r for r in tab(dest/'analysis/box_means.csv') if r['box']=='active'}
    F=by('analysis/multi_summary.csv')
    T=by('analysis/window_temporal.csv')
    pairs=tab(dest/'whole_paired.csv')+tab(dest/'analysis/extra_paired.csv')
    comp=lambda u,v:next(r for r in pairs if r['method']==u and r['reference']==v and r['metric']=='strict_f1')
    effects=tab(dest/'analysis/effects.csv')
    paired=tab(dest/'analysis/effects_paired.csv')
    cal=tab(dest/'analysis/calibration.csv')
    fit=tab(dest/'binding_summary.csv')
    rel={'R01':'人跨坐自行车','R05':'人站在滑板上','R06':'脚踩滑板'}
    name={'replay':'75∶25 原索引','native':'75∶25 本卡重算','frame':'逐帧参考框','oracle_pmv':'已知身份 PMV','oracle_joint':'已知身份四路',
        'shuffle_joint':'打乱记忆四路','link_pmv':'自动关联 PMV','link_joint':'自动关联四路','full':'不压缩'}
    feats={'pmv':'PMV','ds8':'DS8','ds16':'DS16','ds24':'DS24','deepstack':'三路 DS','joint':'四路联合','position':'位置'}
    lines=[]
    add=lines.append
    add('# PMV 与 DeepStack 的对象级行为绑定')
    add('[逐帧交互对照](compare_4090.html)　·　[整片结果](whole_summary.csv)　·　[逐层干预](analysis/effects.csv)　·　[复核记录](identity_review.json)　·　[实验核验](analysis/audit.json)')
    add('Qwen3-VL-8B-Instruct · RTX 4090 48 GB · ShanghaiTech Campus 测试集。沿用 V5、4 fps 和每组 27 × 15 个视觉位置。未接入外部检测器、跟踪器或 ReID 模型。')
    # The narrative case review belongs only to the matching set of evaluated records.
    import hashlib
    stamp=hashlib.sha256(b''.join((dest/x).read_bytes() for x in ['whole_summary.csv','whole_video.csv','analysis/multi_attribution.csv','analysis/window_by_clip.csv'])).hexdigest()
    if (stamp=='9fd1e5c3e1e3ea07161ceca259b306a1321427f5f09e0e4f4b4802f0e7e63ac3' and F['link_joint_202']['category_missing']=='7' and S['link_joint_202']['whole_multi']=='1'
            and S['link_joint_202']['strict_f1']==S['replay_202']['strict_f1'] and S['link_joint_101']['strict_f1']==S['frame_101']['strict_f1']):
        add('## 结论与下一步')
        add('**优先找回漏掉的行为，再验证跨时刻归因。** 在 202 个位置的预算下，动作人物框覆盖增加 16.8 个百分点，但相对回放基线，严格对象行为 F1 在 7 段上全部持平。10 位多行为参与者中，7 位对应的动作类别没有全部出现在顶层预测，1 位类别齐全但只归对一部分，1 位需要合并两条预测，1 位在同一条中完整归因。不压缩也只完整归因 1 位。')
        add('101 个位置时，四路自动关联比回放基线多 7.9 个百分点，但与逐帧参考框、PMV 自动关联均持平。不能把这部分收益单独归给 DeepStack。202 个位置时，四路自动关联比 PMV 自动关联高 6.6 个百分点，逐段看只有 03_0033 改善。重算基线与原索引基线也仅在这一段出现严格 F1 差异。')
        add('**案例 03_0033**　四路自动关联保留 202 个位置时，绿衣者的打斗与奔跑都识别到了，却被分在两条记录中。白衣者找回了摔倒和奔跑，未绑定到打斗。')
        add('**案例 07_0049**　同一设置下整片只报告打斗。第 205 至 352 帧的窗口找到了两人的打斗，第 307 至 454 帧的窗口又找到了两人的跑步。借助参考身份可以把这些动作连起来，模型还没有自行完成合并。')
        add('建议下一次固定总视觉预算，优先比较均匀时间分配与按候选动作片段分配。在相同位置上分别评估类别找回、对象行为配对和同条完整归因。对身份方案增加强度检查，确保打乱历史原型确实能改变足够多的选点。')
    add('## 1　先看完整视频里的对象归因')
    for k in (202,101):
        m=lambda p:p+'_'+str(k)
        r=S[m('replay')];j=S[m('link_joint')];p=S[m('link_pmv')];f=S[m('frame')]
        q=comp(m('link_joint'),m('replay'))
        add(f"### 每对保留 {k} 个位置（{fmt(k/405)}）")
        add(f"从原索引切换到四路自动关联，动作人物框覆盖从 {fmt(C[m('replay')]['mean'])} 到 {fmt(C[m('link_joint')]['mean'])}。严格对象行为 F1 从 {fmt(r['strict_f1'])} 到 {fmt(j['strict_f1'])}，差 {diff(j['strict_f1'],r['strict_f1'])} 个百分点，配对重抽样 95% 区间 {cid(q)}。逐视频有 {q['wins']} 段升高、{q['ties']} 段持平、{q['losses']} 段下降。")
        def row(h):
            u=h+'_405' if h=='full' else m(h)
            z=S[u]
            return [name[h],fmt(C[u]['mean']),fmt(z['category_f1']),fmt(z['strict_f1']),fmt(z['inclusive_f1']),f"{z['actor_strict']}/{z['actor_pred']}/{z['actor_gt']}",f"{z['whole_multi']}/10",f"{z['valid']}/7"]
        add(txttable(['选点方案','动作框覆盖','类别 F1','严格对象行为 F1','含可能匹配 F1','命中/预测/参考','完整绑定','有效'],[row(h)for h in ['full','replay','native','frame','oracle_pmv','oracle_joint','shuffle_joint','link_pmv','link_joint']]))
        a=comp(m('link_joint'),m('link_pmv'));b0=comp(m('oracle_joint'),m('shuffle_joint'));u=comp(m('link_joint'),m('frame'))
        add(f"控制参考框后，自动关联四路相对逐帧参考框的严格 F1 差 {100*float(u['delta']):+.1f} 个百分点，区间 {cid(u)}。自动关联四路相对只用 PMV 差 {100*float(a['delta']):+.1f} 个百分点，区间 {cid(a)}。已知身份四路相对打乱记忆差 {100*float(b0['delta']):+.1f} 个百分点，区间 {cid(b0)}。")
    add('对每组主要对照还做了按视频互换方法标签的 128 种精确置换，以及逐段剔除后的严格 F1 差值检查，见 [小样本敏感性](analysis/strict_sensitivity.csv)。')
    add('7 段视频包含 13 位异常参与者、24 个对象行为配对、10 位多行为参与者。严格 F1 合并所有视频的计数，一位主体的同一行为至多命中一次，重复预测仍计入分母。完整绑定要求在同一条记录中把全部标签精确分给该人。自动关联仍从参考框提取身份特征，只隐藏身份编号。所有方案在送入大模型时都使用相同位置上的 PMV 与三路 DeepStack。')
    add('两组压缩率分别按每组 405 个位置计算。动作框覆盖按面积加权，先在视频内平均，再按视频等权。配对区间按视频有放回重抽 10,000 次，视频数量少，未校正多重比较。')
    add('## 2　身份关联究竟换了多少位置')
    mask=tab(dest/'mask_change.csv')
    changes=[]
    for k in ['202','101']:
        for u,v in [('native','replay'),('frame','replay'),('oracle_joint','oracle_pmv'),('link_joint','link_pmv'),('link_joint','oracle_joint'),('shuffle_joint','oracle_joint')]:
            z=[r for r in mask if r['budget']==k and r['method']==u and r['reference']==v]
            assert len(z)==7
            n=lambda field:sum(int(r[field]) for r in z)
            key=lambda p:p+'_'+k
            same=[r for r in tab(dest/'analysis/paired_masks.csv') if r['scope']=='whole' and {r['first'],r['second']}=={key(u),key(v)}]
            assert len(same)==7
            changes.append([k,name[u],name[v],n('changed_slots'),fmt(n('changed_slots')/(int(k)*n('groups')),3),
               f"{n('changed_groups')}/{n('groups')}",str(sum(int(r['same_answer'])for r in same))+'/7'])
    add(txttable(['预算','方案','对照','替换位置','占保留位置','变化帧对','完全相同回答'],changes))
    add(f"七段视频共有 {audit['whole_pairs']} 个帧对，有人物框的 {audit['edited_candidates']} 个帧对才会触发对象选点，占 {fmt(audit['edited_candidates']/audit['whole_pairs'])}。其余位置按原 75∶25 策略回放。参考框只引导对其中一部分位置的重新选择。比较四路与 PMV 时应同时看实际替换量，以免把两个近似相同的输入当作强干预。")
    add('## 3　滑窗识别与跨窗口归因')
    add('按 12 个帧对、步长 8 个帧对滑动，片尾再对齐，一共 34 个窗口。窗口复用对应位置的选择掩码，语言模型独立解码。窗口级计分要求窗口内至少一张采样帧落在参考事件区间内。同一窗口、同一对象的相同行为去重。')
    tmp=[]
    for p in ['replay','oracle_joint','link_joint']:
        h=p+'_202';z=T[h]
        tmp.append([name[p],fmt(z['temporal_class_f1']),fmt(z['temporal_strict_f1']),f"{z['actor_strict']}/{z['actor_pred']}/{z['actor_gt']}",
                    f"{S[h]['whole_multi']}/10",f"{z['strict_exact']}/10",f"{z['strict_union']}/10",f"{z['aligned_union']}/10"])
    add(txttable(['方法','窗口类别 F1','窗口严格 F1','命中/预测/参考','整片同条完整','任一窗口同条完整','参考身份并集','加时间限制的并集'],tmp))
    add(f"窗口共保留 {int(T['replay_202']['visual_kept']):,} 个视觉位置，整片 202 预算共保留 {int(S['replay_202']['visual_kept']):,} 个。重叠窗口重复使用输入，窗口和整片的计算量不同。并集需要评测时的真实身份，只表示多个窗口合在一起能找回多少行为，不能当作自动跨窗口绑定。")
    add('### 整片中多行为参与者的错误分解')
    def row(h):
        z=F[h];p,k=h.rsplit('_',1)
        return [name[p]+' '+k,*[z[x]for x in ['strict_exact','category_missing','identity_unresolved','partial_identity','split','extra_labels']]]
    add(txttable(['方法','完整','缺类别','未严格定位','仅部分绑定','分散在多条','混入其他类别'],[row(h)for h in ['full_405','replay_202','frame_202','oracle_joint_202','shuffle_joint_202','link_pmv_202','link_joint_202','replay_101','link_joint_101']]))
    add('每行分解 10 位多行为参与者。缺类别表示整片顶层标签未覆盖该人的全部异常。未严格定位表示类别存在，但没有任何一条严格对应此人。仅部分绑定表示找到了人，未正确归入该人的全部行为。分散在多条表示有全部行为，但需要把不同的输出记录合在一起。详细原因见 [逐人归因表](analysis/multi_attribution.csv)。')
    add('## 4　关系定位与逐层干预')
    add('三折按场景隔离。每种关系对比同一帧对里真正与器材交互的人和对照人，脚踩滑板使用脚部区域。方向读出按各路单独标准化后合并，定位胜率按视频等权。位置干预在两个人各自独有的区域选等数量的位置，每侧最多 6 个，将对应特征换成本帧对该路的空间均值。')
    add('干预效应是替换目标后“是”与“否”的 logit 差值下降量减去替换对照后的下降量。正值表示目标位置更影响回答。问题询问整个画面里是否存在该关系，因此该结果不能独立证明模型知道器材属于谁。')
    def effect(r):
        z=next(s for s in fit if s['concept']==r['concept']and s['method']==r['method'])
        return [rel[r['concept']],feats[r['method']],r['n'],fmt(z['win']),fx(r['target_drop']),fx(r['control_drop']),fx(r['delta']),f"[{fx(r['lower'])}, {fx(r['upper'])}]"]
    add(txttable(['关系','干预路径','视频数','定位胜率','目标下降','对照下降','差值','95% 区间'],[effect(r) for r in effects]))
    add('### 四路联合与 PMV 的直接比较')
    add(txttable(['关系','四路减 PMV','配对 95% 区间','视频数'],[[rel[r['concept']],fx(r['diff']),f"[{fx(r['lo'])}, {fx(r['hi'])}]",r['n']]for r in paired if r['method']=='joint']))
    add('34 个关系对照分别做了 6 种干预，共 204 组。三项四路与 PMV 的配对区间均跨零。脚踩滑板仅 3 段视频，不适合据此选择某一路。')
    add('## 5　身份识别与数值复核')
    idrows=[r for r in tab(dest/'retrieval_summary.csv')if r['panel']=='multi'and r['scope']=='all']
    add(txttable(['身份特征','首选命中','一对一匹配','首选相对 PMV 之差','配对 95% 区间'],[[feats[r['method']],fmt(r['top1']),fmt(r['one_to_one']),f"{100*float(r['delta']):+.1f} 个百分点",cid(r)] for r in idrows]))
    add('252 次跨时间身份查询来自 7 段视频，同一视频内先平均。特征提取使用给定参考框。身份检索与语言模型能否按对象输出全部行为属于两项不同测试。')
    n=sum(r['legacy_pass']=='True' for r in cal)
    add(f"跨卡复算有 {len(cal)-n}/9 个方向未通过原定余弦相似度大于 0.99 的检查。保留原始失败日志，未改动旧方向。4090 上按相同校准样本为 PMV 单独反传，再和同卡四路联合反传核对，共 {sum(int(r['examples'])for r in cal)} 次校准样本计算，各折聚合余弦相似度均达到 {min(float(r['same_device_cos'])for r in cal):.6f}。这里使用同卡方向报告关系定位，旧 PMV 方向在 [对照表](binding_summary.csv) 的 legacy_pmv 和 legacy_joint 中另列。上述干预本身不依赖方向读出。整片选择沿用原 12 个概念的投影，保留了旧索引与本卡重算两条基线。")
    add('## 6　输出核验和适用范围')
    add(f"共 {audit['runs']} 份生成，其中整片 {audit['whole']} 份，窗口 {audit['window_runs']} 份。可解析 {audit['valid']} 份，满足完整结构约束 {audit['schema']} 份，正常终止 {audit['eos']} 份。失败样本保留在分母。选点与 V5 哈希逐例核验，共 {audit['same_mask_pairs']} 组相同输入对，其中 {audit['same_input_conflicts']} 组的回答不一致。峰值显存分配 {audit['max_gib']:.1f} GiB。")
    add(f"身份复核复用 {audit['prior_keys']} 个完全相同的历史键，对 {audit['new_keys']} 个新的描述键隐藏方法名后复核。严格匹配依据服装、裤长、携带物与路线等充分且一致的线索。可能匹配保留有区分力但存在局部矛盾的条目。仅复述动作或严重冲突不计命中。属于助手依据已有标注做的文本复核，未经过独立人工复核。")
    add('整片和滑窗覆盖的是已选出的 7 段多行为视频。其参考行为包含跑步、跳跃、打斗、摔倒和抛掷，不代表 107 段视频或全部 11 类的独立测试集表现。')
    (dest/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf-8')
if __name__=='__main__':make()

