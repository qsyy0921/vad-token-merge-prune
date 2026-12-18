from score import *
names={'base':'每组等额 75∶25','change':'变化调时','temporal':'语义调时','shift':'时序错位','local':'局部重选','joint':'语义调时＋局部重选','link':'沿 PMV 对应传播','broken':'打乱对应','motionloc':'仅变化选点','semloc':'仅语义选点','spatialshift':'空间错位','motionboth':'变化调时＋变化选点','motmatched':'语义调时＋变化选点','semmatched':'语义调时＋纯语义选点'}
zh='骑自行车 跑步 滑滑板 跳跃 汽车行驶 打斗 骑摩托车 摔倒 抛掷 推婴儿车 手推货车'.split()
def fmt(x):return f'{float(x)*100:.1f}%'
def f(x):return f'{float(x):.3f}'
def pt(x):return f'{float(x)*100:+.1f}'
def report():
    assert EXTRA
    lines=[]
    add=lines.append
    def table(fields,rr):
        q=lambda r:'| '+' | '.join(str(v)for v in r)+' |'
        add('\n'.join([q(fields),q(['---']*len(fields)),*(q(row) for row in rr)]))
    P=D/'diagnostics'
    Q=w.read(P/'verified.json')
    I=w.read(A/'verified.json')
    Z={r['method']:r for r in tab(A/'summary.csv')}
    paired_table={(r['method'],r['reference']):r for r in tab(A/'paired.csv') if r['metric']=='strict_f1'}
    fair={r['method']:r for r in tab(A/'complete_cases.csv')}
    M1={r['method']:float(r['pixels'])for r in tab(D/'pixel_summary.csv')}
    sub=tab(P/'label_summary.csv')
    s=sub[0]
    add('# 无参考框的事件证据与等总预算压缩')
    add('[查看逐帧选点和时间分配](timeline.html)　·　[主实验](primary/summary.csv)　·　[含补充对照](combined/summary.csv)　·　[逐人分析](combined/attribution.csv)　·　[数值核验](combined/verified.json)')
    add('本轮用 Qwen3-VL-8B-Instruct，在同一台 RTX 4090 上比较 101 和 202 两个平均预算。100 段做时段与区域诊断，沿用前一轮的 7 段多行为视频做整片生成。类别、人物框、身份、事件区间和像素掩码只参与评测。已有 DaP 方向按场景分折校准，同一段视频使用本折以外的校准样本。')
    add('## 主要发现')
    add('1. 在已知要查哪一类动作的诊断里，对应语义分数能定位部分事件。自动把 11 路线索合成一个分配分数后，时段区分能力与只用特征变化接近。')
    add('2. 总预算不变时，调整时间分配和局部位置提高了异常像素覆盖。变化对照同样有较大收益，不能把全部提升归因于 DaP 语义。')
    add('3. 在 7 段上，语义调时比等额基线的严格对象行为 F1 在平均 101 个位置时高 12.9 个百分点，按视频重抽样的 95% 区间跨零。没有足够证据表明沿 PMV 匹配传播分数能稳定改善完整归因。')
    add('4. 202 个位置时，语义调时与局部重选合用的严格对象行为 F1 为 69.8%，基线为 65.0%。统一拿掉包含截断输出的 03_0033 后，两者变为 60.6% 和 64.5%。单段视频足以改变排序。')
    add('5. 14 种方法在两档预算下，同一条记录精确绑定的人数最多是 1/10。202 位置的时空联合方案中，7 人对应的行为类别未完全找回，另有 2 人需要合并多条输出才找齐动作。应单独测动作是否进入标签和同一人是否被拆开。')
    add('## 1　能否找到异常发生的时段')
    add('从已有 62 个方向里预先指定 11 组视觉线索。每个网格位置扣除本视频这一位置的时间中位数，降低静态背景和跨语义共同激活的影响。通过相邻帧对的变化构造单独对照。每个动作的分数取其局部响应最强的 6 个位置的均值，再做三点平滑。自动预算分数用最高两类的均值占 75%，四路特征变化占 25%。全片离线选点，不假设一个双帧 Token 已经编码了完整的动作过程。')
    add(f"100 段共 {Q['pairs']:,} 个帧对、160 个去重事件。121 个视频与类别的组合中，{Q['classified']} 个同时存在动作时段和其他时段，可计算 AUC。评测把两张采样帧中至少一张落在事件区间的帧对记为正例。先对每段视频内的类别平均，再对视频平均。")
    add(f"指定类别后，对应方向的 AUC 为 {f(s['cue'])}，其余十类方向的平均 AUC 为 {f(s['other'])}，配对差值 95% 区间 [{f(s['cue_other_lo'])}, {f(s['cue_other_hi'])}]。这是一项给定类别的定位测试，不能直接读作 11 类识别准确率。自动分配分数为 {f(s['temporal'])}，变化基线为 {f(s['motion'])}，两者之差的区间为 [{f(s['temporal_motion_lo'])}, {f(s['temporal_motion_hi'])}]。")
    bylabel={r['label']:r for r in sub}
    table(['动作','可排名视频','对应语义 AUC','其他语义 AUC','变化 AUC','自动分配 AUC','对应语义 AP'],[[a,bylabel[k]['videos'],*[f(bylabel[k][q])for q in ['cue','other','motion','temporal','cue_ap']]]for a,k in zip(zh,CUES)])
    add('例如摔倒的对应语义 AUC 为 0.909，而自动分配为 0.495。这提示跨类别合并可能丢失稀有动作的时间线索。摔倒只有 5 段，抛掷和婴儿车各 3 段，手推货车仅 1 段，需要扩大独立评测。')
    add('## 2　Token 分到了哪里')
    add('以同一段视频的帧对数乘以 101 或 202 作为精确预算，每组至少保留 56 或 111 个位置，至多保留 146 或 293 个。按帧对得分排序并对称分配整数配额。时序错位对照把同一份配额循环移动半段视频。局部重选将约 25% 的配额优先留给证据位置，其余从原 75∶25 选点中补齐。保留全部非视觉 Token，PMV 和三路 DeepStack 共享同一套原始位置及 M-RoPE 坐标。')
    table(['事件组','平均预算','采到／参考事件','变化调时','语义调时','时序错位','语义调时增／减'],[[{'all':'全部','short':'不超过 1 秒','long':'超过 1 秒'}[r['scope']],r['k'],r['sampled']+'/'+r['unique_events'],fmt(r['change']),fmt(r['temporal']),fmt(r['shift']),r['temporal_added']+'/'+r['temporal_lost']]for r in tab(P/'allocation.csv')])
    add('表中百分比是事件内的平均配额相对等额基线的比例，先对视频内各事件等权，再对视频等权。13 个不超过一秒的事件来自 8 段视频，12 个获得额外预算。这不能说明模型一定能识别这些动作。')
    add('像素覆盖按激活帧对中保留网格与复核异常掩码的精确相交面积计算，先对帧对取平均，再对视频取平均。掩码可能含多人，不能单独证明身份绑定。下表的星号为看过主实验的覆盖数据后添加的探索性对照。')
    table(['选点方案','101 位置覆盖','202 位置覆盖'],[[names[m]+(' *'if m in MORE else ''),*[fmt(M1[m+'_'+str(k)])for k in K]]for m in M])
    add('以每对 101 个位置为例，语义调时相对错时对照的平均覆盖差为 +9.3 个百分点，95% 区间 [+7.7, +10.9]。但相对仅按变化调时只差 +0.2 个百分点，区间 [−0.6, +1.1]。调整时段有用，现有证据不足以单独确认语义组合的额外贡献。')
    add('## 3　完整视频生成')
    add('本轮等额基线重新计算同卡 75∶25 索引，与上一轮 native 匹配。每种策略每段视频使用相同 V5、采样帧和总输入长度，按相同预算 8 条成批解码，上限 512 个生成 Token。主实验每段每预算 8 种方案。补充实验每批 6 种新对照和 2 种锚点复跑，复跑结果只检验一致性。')
    for k in (101,202):
        add(f'### 平均保留 {k} / 405 个位置')
        def line(m):
            r=Z[f'{m}_{k}']
            return [names[m]+(' *'if m in MORE else ''),fmt(r['category_f1']),fmt(r['strict_f1']),fmt(r['inclusive_f1']),
                r['actor_strict']+'/'+r['actor_pred']+'/'+r['actor_gt'],r['all_labels']+'/10',r['union_correct']+'/10',r['whole_multi']+'/10',r['valid']+'/7']
        table(['策略','类别 F1','严格对象 F1','含可能匹配 F1','命中/预测/参考','类别齐全','按人并集','同条精确','有效'],[line(m)for m in M])
    add('类别和对象行为 F1 均为微平均。对象的同一行为至多匹配一次，重复预测仍进入分母。10 位多行为参与者分别统计整片标签是否覆盖其全部动作、严格匹配此人的多条记录是否合起来覆盖全部动作、模型能否在同一条记录中精确写齐。按人并集依赖参考身份，不代表系统自动完成合并。')
    add('### 严格对象行为 F1 的配对差值')
    def delta(k,u,v):
        q=paired_table[f'{u}_{k}',f'{v}_{k}']
        return [k,names[u],names[v],pt(q['delta']),f"[{pt(q['low'])}, {pt(q['high'])}]",q['wins']+'/'+q['ties']+'/'+q['losses'],f(q['p_two_sided'])]
    table(['预算','策略','对照','差值（百分点）','95% 区间','胜／平／负','双侧 p'],[delta(k,x,y)for k in K for x,y in [
         ('temporal','base'),('temporal','change'),('temporal','shift'),('joint','base'),('link','joint'),('link','broken'),
         ('local','motionloc'),('joint','motmatched'),('joint','motionboth')]])
    add('区间来自按视频配对重抽样 10,000 次。双侧检验枚举 7 段视频互换两方案得分的 128 种组合，未做多重比较校正。不能根据多种方法里的最高单点成绩认定优胜。')
    add('## 4　身份传播与误差')
    r=Q['traj']
    add(f"同一位置前后两组的 PMV 各自减去空间均值，在半径两格的邻域找互为最佳的匹配。通过相似度和间距检查后，沿对应边最多传播两组证据。打乱对照对同一组边重新排列来源，检验正确对应是否重要。原始 Token 向量没有被平均或替换。相邻标注时刻上有 {r['available']} 个可评测的无歧义起点，其中接受 {r['accepted']} 个，{r['correct']} 个落在下一帧对同一人物框内。相同起点保持原位有 {r['stationary']} 个命中。这是局部对应检查，不能据此认定建立了长期身份。")
    invalid=[q for q in tab(A/'checks.csv')if q['valid']=='0']
    add(f"总生成 {I['generated']} 份，含 {I['repeat']} 份重复检查。{I['valid']} 份可解析，{I['schema']} 份通过结构约束，{I['normal_stop']} 份正常结束。等额基线与上一轮同卡结果逐字一致 {I['base_parity']}/14，补充批次复跑一致 {I['repeat_parity']}/{I['repeat']}。峰值分配 {I['peak_gib']:.1f} GiB。")
    if invalid:
        add('保留所有失败原文，无法解析的回答按空预测计入评分。出现失败的条件为 '+ '、'.join(q['video']+' / '+q['method']for q in invalid)+'。下表按预算统一剔除有任一方法无法解析的视频，以检验敏感性。')
        table(['预算','共同视频数','共同剔除','基线','语义调时','调时＋重选','PMV 传播'],[[k,fair[f'base_{k}']['n'],fair[f'base_{k}']['excluded'] or '无',*[fmt(fair[f'{m}_{k}']['strict_f1'])for m in ('base','temporal','joint','link')]]for k in K])
    add('两份截断均发生在 03_0033，分别是 202 预算下的 PMV 传播和变化调时加变化选点。保留 512 Token 上限，不另换生成参数。若假设该段 5 个参考对象行为全部正确且不增加误报，严格 F1 的乐观上限分别为 69.8% 和 65.1%。这两项是敏感性估计，不计入实测成绩。')
    add(f"复用了 {I['known']} 个历史描述键，新增 {I['new']} 个。根据参考衣着、裤长、携带物和路线，隐藏策略名后做文本身份匹配，严格与可能匹配分别计分。此为助手辅助复核，未经独立人工复核。")
    add('评测按结构化英文标签计分。个别输出在动作描述里写到跑开，却只标注 fighting。不能由文字补填标签。参见[可能提到跑步但未列出类别的记录](combined/running_mentions.csv)。')
    add('例如 03_0033 的两位参与者在 202 位置时空联合方案中，动作分别出现在多条记录，类别已齐但没有按人合好。01_0026 的若干回答写到两人跑开，却只返回了打斗标签。建议下一步先固定视觉输入，在同预算下将逐事件动作读取与身份合并分开验证，并以同条精确完整率作为主要指标。')
    add('## 5　如何使用结果')
    add('看具体时刻与网格可使用[离线交互页](timeline.html)。前 7 段提供 V5 回答及每一组的第一帧，其他 93 段提供分数与预算。完整的[事件预算表](diagnostics/events.csv)、[像素配对结果](diagnostics/pixel_paired.csv)、[逐人归因](combined/attribution.csv)、[逐段检测](combined/video.csv)和[配对敏感性](combined/paired.csv)可用于复查。')
    add('当前所有结果来自同一测试集，7 段还用于上一轮开发与诊断，不是独立确认集。视觉覆盖、给定标签的时段定位、自动整片识别和跨行为归因是四个不同的检验。')
    (D/'REPORT.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8',newline='\n')
if __name__=='__main__':report()

