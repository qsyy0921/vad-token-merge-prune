# 无参考框的事件级 Token 分配实验

本轮代码位于 `temporal_4090`。本机报告在 [results/temporal_4090/REPORT.md](../results/temporal_4090/REPORT.md)，交互页为 [timeline.html](../results/temporal_4090/timeline.html)。服务器对应目录为项目下的 `outputs/temporal_4090`。

## 实验约定

使用原 100 段有效测试视频对应的场景留出折、4 fps 原始采样帧、冻结的 DaP 校准方向和相同的 Qwen3-VL-8B-Instruct 权重。保留之前绑定实验的 7 段作为端到端比较组。帧对提供 405 个位置，压缩预算是帧对数乘以 101 或 202。所有方案按实际留存位置裁短输入，保留时间戳等非视觉内容，并将同一布尔掩码用于 PMV、三路 DeepStack 和三维位置。相同视频同一预算的输入长度需完全一致。

1. `extract.py` 读取原始帧、视频元数据、折和投影权重。生成 62 维语义响应、原有 12 维分数、PMV 范数、四路特征的相邻变化以及互相匹配的 PMV 候选。模型离线运行。
2. `policy.py` 从方向编号定义动作线索组合。时间维以每个位置的中位响应为背景，在全片内归一化。四路变化是同一网格与相邻帧对的余弦距离。按事件分数排名调度整数配额。没有把分数解释为某一个 Token 自带完整动作时间信息。
3. `plan.py` 只使用这些特征生成计划，不读取人物框、行为标签、事件区间或异常掩码。空间重选方案优先保留约四分之一的候选证据位置，剩下的位置从 75∶25 混合基线选择。已选位置保留原特征。跨帧分支只传播打分，不传播图像向量或身份编号。PMV 在前后两组半径 2 格内双向择优，余弦相似度须大于 0.2，前两名差值须超过 0.02，最多传播两组。
4. `diagnostics.py` 在计划冻结后使用参考标注做时段及空间检验。主实验的 8 个方法、语义组合与代码哈希见 `selection_spec.json`。`controls.py`、`supplement.py` 是查看覆盖结果后新增的空间对照，单列为探索性结果。
5. `decode.py` 沿用原整片批解码实现，将原先逐对等数的断言改为每段等总预算及每对合法范围的断言。补充批次用 `extra_decode.py`，重复主批次的 base 和 joint 以核验回答稳定性。每组内所有方案均使用原始 V5，回答上限为 512 个 Token。
6. `review.py` 隐藏方法名，依据已复核的描述键复用身份判断。新键由助手对照参考外观与路线标注匹配。严格匹配、可能匹配和未匹配分别编码，单一预测只能对应一个主体。同一身份同一标签的重复预测只命中一次。参考身份只用于评价。新回答的原文均保留。
7. `score.py` 检查索引、预算、非视觉长度和原始输出。相同视频内互换方法标签，枚举全部 128 个组合。配对重抽样以视频为单位。`combined/complete_cases.csv` 在各档预算中排除任一方法失败的视频，属于敏感性分析。正文主指标仍计入失败。

## 在服务器上查看与复核

```bash
cd /root/rivermind-data/experiments/dap_pmv
source ./env_4090.sh
(cd outputs/temporal_4090 && sha256sum --quiet -c plans.sha256 && sha256sum --quiet -c decode.sha256)
```

要从原始视觉输入开始重新生成，请在有原项目输入和依赖的独立副本内使用空的 `outputs/temporal_4090` 目录，保留原 `outputs/main`、`outputs/next` 和 `outputs/binding`。主流程如下。

```bash
source ./env_4090.sh
python -Bu run_4090.py temporal_4090/extract.py
python -Bu temporal_4090/plan.py
python -Bu temporal_4090/diagnostics.py
python -Bu run_4090.py temporal_4090/decode.py
python -Bu temporal_4090/controls.py
python -Bu temporal_4090/supplement.py
python -Bu temporal_4090/verify_plans.py
python -Bu run_4090.py temporal_4090/extra_decode.py
```

用 `python -B temporal_4090/review.py 01_0026` 查看一段，按主批次、补充批次顺序核对。补充批次加 `--extra`。将视频编号改成 `视频编号=复核编码串` 写入。1 至 4 是明确的 P01 至 P04，a 至 d 是可能匹配，短横线是未匹配。只在描述键完全相同时沿用保存的判断。复核结束后执行下列命令。

```bash
python -B temporal_4090/score.py
python -B temporal_4090/score.py --extra
python -B temporal_4090/report.py --extra
python -B temporal_4090/viewer.py --extra
```

报告的案例解释只适用于本轮冻结输出。报告中的定性判断、敏感性解释如换用新输出需重新核对。重新生成交互页需要原始采样帧。离线结果包附带完整交互页，无需运行模型。可用安装 NumPy 和 Pillow 的 Python 给上述计分命令加 `--local` 读取本机保存的预测。结果包不含模型、全量原图、服务器原始特征映射和虚拟环境。

## 结果目录

- `diagnostics` 保存每段、每个标注事件、每类动作的时序定位与像素覆盖结果。
- `plans` 和 `supplement/plans` 的掩码逐行按小端位序打包。用 `np.unpackbits(a, axis=1, count=405, bitorder="little")` 解码。行号是零起始的帧对序号。
- `videos` 和 `supplement/videos` 保存逐次 V5 输出及严格递增的保留索引。索引除以 405 的整数商为帧对编号，余数是行优先的空间位置。
- `primary` 独立保存主实验评分。`combined` 合并 14 种不同条件，不重复计入补充批次的锚点。`combined/verified.json` 记录复核、结构和一致性检查。
