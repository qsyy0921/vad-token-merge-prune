# DaP 在 Qwen3-VL 主路 PMV 上的语义读出与压缩

这是 ShanghaiTech Campus 内部验证项目。模型和原数据仅供读取，全部脚本在独立目录中运行。没有微调模型。实验仅用视觉帧。

## 四步对照实验

[研究报告](results/next/REPORT.md) · [离线逐片比较](results/next/compare.html) · [全部策略汇总](results/next/4_expand/summary.csv) · [概念证据表](results/next/4_expand/evidence.csv)

在本地项目根目录用 Python 和 NumPy 可独立校验整个结果包，不需要显卡或原始视频。

```bash
python src/check_study.py
python src/study_score.py 4 --local --score
python src/study_robust.py 4 --local
```

- 服务器项目的追加输出统一在 `outputs/next`。它依赖原始的 `outputs/main`、完整视频位置索引与已冻结的 12 个方向。服务器有全部依赖。不要在同一路径混用不同版本的输入。另行复跑时在独立项目副本中使用相同布局，`PMV_RUN` 取默认 main。原始 107 段结果仍保存在主实验中。追加实验对 100 段有效视频产生 1,200 条整片推理记录。V5 文本的逐字节副本在 `data/v5.txt`。
- 在服务器按下方顺序运行。V5 生成只读视频帧、模型、题目和所属折，位置选择不读人工框或事件真值。第 2 步复用旧的两种端点索引，第 3 步重算并检查两端相同。复核与评分另行执行。

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python src/ablate.py
.venv/bin/python src/replace.py
.venv/bin/python src/study_video.py 2
.venv/bin/python src/study_tables.py
.venv/bin/python src/auc_pairs.py
.venv/bin/python src/study_video.py 3
.venv/bin/python src/extend.py
.venv/bin/python src/study_video.py 4
```

依次对 2、3、4 执行 `python src/study_score.py 2 --score` 及 `python src/study_robust.py 2`，将数字替换成相应阶段。后面的阶段会复用早先已核对的主体。新回答可通过 `python src/study_score.py 2` 查看待匹配候选，`--grade` 编码与原实验相同。已经存在的身份复核文件以回答哈希锁定，改动回答后应在新的结果目录重新核对。最后运行 `python src/check_study.py --server` 以及 `python src/study_view.py`。本地重建可视化时使用 `--local --frames "F:\基于语义的token压缩\shanghaitech-capus\test\frames"`。

### 新增方向的来源与边界

1. `data/concepts62.json` 给出 62 个既定问题、正反例与未知条件。保留原 12 个方向，对新增 50 个问题求相同的 yes 与 no 对数值之差相对于主路 PMV 的梯度。没有优化模型权重。相同画面窗口与问题的单样本梯度可以缓存，聚合时只取当前折以外的视频。矩阵 `4_expand/fold_A.npz` 等包含按 `ids` 顺序保存的 W 和 U，单位置读出为 W 的对应行与 x − U 的对应行做内积。
2. `configs/body_anchors.txt` 按原初标编号记录头、手臂、手、膝的粗定位。四位编码的前后两位分别为相对人框的横向和纵向百分数，短横线表示未知。后缀 O02r、O02l 用来构造前轮和车把候选，O03 用滑板框近似板面。其他后缀是姿态或关系候选。位置由 AI 看图估计。候选窗有偏差，不能用作精细人体关键点真值。
3. `configs/event_anchors.txt` 每行给出视频、抽样帧对首帧、1 或 2 个 xyxy 区域和概念编号。单框表示两帧共用窗口，概念前的减号表示显式反例。采用原数据的校园视频和辅助动作索引定位后看帧，未直接把动作标签映射为部位或接触真值。其他器具或人体部位提供弱反例，未提及的状态默认未知。`windows.json` 和 `calibration.json` 分别保存新增候选窗口及实际入选校准记录。区域类型可查 kind。
4. 逐折从其他两组取每种符号最多 16 个不同视频，按符号平衡，先视频内再视频间平均。每种符号不足 4 个时补入无标签上下文至最多 12 条，完全缺少一侧时仅使用无标签上下文。标签只参与选样。无标签上下文的 y 为 null，不能作为正例或反例。附加方向的 AUROC 仅对校准和留出均有双侧样本的折作描述性平均。窗口、样本量与原始 12 方向不同。
5. 扩展时沿用按文件顺序循环、跳过重复网格、整组满足预算就停止的规则。101 和 202 均非 62 的整数倍，最后一轮偏向靠前的概念。补充的双帧干预复用校准问题，在完整画面上运行。中心指代可能与画面不一致，结果只供诊断。不能把扩展策略的端到端表现当成 62 项逐一验证。
6. `scene_paired.csv` 以视频编号前两位为场景，按整组场景有放回成对抽取 10,000 次，每次以加总命中数和分母重新计算微 F1，另列逐一移除一个场景的差值范围。`paired.csv` 按视频成对重抽。以上结果均来自同一测试集的探索性比较。

## 运行位置与入口

- 服务器项目位于 `/root/rivermind-data/experiments/dap_pmv`，确定性实验写到 `outputs/main`。服务器的 `outputs/directions` 是早期数值复跑对照。电脑端在 `C:\vad\dap_pmv` 下保存代码、输入小表和 `results`。本机的 results 省去了完整逐帧投影和逐样本梯度。
- 独立虚拟环境使用系统的 PyTorch、CUDA 和数值计算库，另有本项目专用的 Transformers 等依赖。重建时参见 [requirements.txt](requirements.txt)。配置见 [configs/default.json](configs/default.json)。可用 `PMV_MODEL` 和 `CAMPUS_PATH` 更换模型和服务器数据绝对路径。
- 原图按 `testing/frames/视频编号/三位帧号.jpg` 读取，清单位于数据根目录的 `video_manifest.jsonl`，提示词使用该目录的 `prompts/v5.txt`。外部路径均在服务器上解析。
- `data` 保存 394 条帧对初标、2,780 个保守候选、空背景、配对、三折划分、题目及 606 张原帧的哈希。对象缺失按片内指定主体判断，不能直接当整张画面无目标。六段排除视频和一个重复副本不参与校准或评价。

## 复跑

以下命令在服务器项目目录内执行。为保护现有输出，复跑时把 PMV_RUN 设为新的子目录名。相同目录下已有的方向、逐帧投影和视频回答会被跳过。配置、样本或代码变化后请换一个目录名。

```bash
cd /root/rivermind-data/experiments/dap_pmv
source .venv/bin/activate
export HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PMV_RUN=replication_01
python -m unittest discover -s tests -v
python src/campus.py
python -u src/fit.py
python -u src/project.py
python src/measure.py
python -u src/intervene.py --folds BAC --cap 6
python -u src/transfer.py
python -u src/video.py --ratio 0.25
python -u src/video.py --ratio 0.5 --policies semantic uniform random norm
python src/visuals.py
python src/summarize.py
python src/export.py
```

`src/summarize.py --review` 仅供汇总本次固定的生成结果。两份 pilot_review 文件记录逐条 AI 复看意见，生成答案有任何变化都需重新匹配。它们不参与选取 Token。运行训练或推理脚本时不会打开复看意见文件。另存的结果搭配原始的 v5 文本和配置使用。

## 核心实现

1. [campus.py](src/campus.py) 使用 4 FPS，按视频总帧数和容器帧率等距取样，再两帧一组。奇数末帧只在完整视频推理时复制补齐。两个帧框分别与 PMV 网格相交，再平均两份覆盖率，不填充两框之间的移动路径。
2. [engine.py](src/engine.py) 调用 Qwen 官方视频预处理器，固定尺寸，关闭二次采样。仅对主路 Merger 的 4096 维向量求导，DeepStack 三路保留并视作常量。保留显式注意力掩码，避免多维位置被识别成打包样本。比较官方处理后的词序列、像素、前向结果、共享偏移与逐位置梯度之和、空间标记、100% 保留路径及官方贪心生成前八个词元。
3. [fit.py](src/fit.py) 参考 [DaP 第 4 节](https://arxiv.org/html/2611.34515v1#S4) 的闭式读出。在校准池中按正负等量抽样，每个语义每种标签最多 16 个独立视频，每视频每种标签只取一对，按框优先选择清楚的大目标。校准输入为固定窗口的两帧裁剪，缩放到 384 × 384。每个概念单独提问，验证前导空格的 yes、no 各只占一个 Token。对两帧框相交的网格位置求相同 logit 差的梯度之和，视频内平均后再跨视频平均。忽略答案先验，保存区域特征中心。
4. [project.py](src/project.py) 对每个留出视频的评估帧对按全视野投影。标注用于确定待评价的时间与事后计分，不向模型传入框和类别。每折 [12,4096] 的 W 与 mu 以及 12 维的 b 都在 weights 下。NumPy 计算使用 `scores = x.astype("float32") @ W.T - b`，其中 `b = (W * mu).sum(1)`。同一时间组的两帧共享一张分数图。三个空间网格分别是 27 × 15、36 × 20、54 × 30。
5. [measure.py](src/measure.py) 按同一视频在每个类别正负两侧等权计算区域 AUROC、AP。定位按视频平均，再按三折宏平均。首位命中以最高分格与其中一帧的框相交为准。前 5% 覆盖按相交面积计算。区域命中不代表像素级定位。人体对照为空背景，部位对照来自同一人不重叠的另一部位内部，姿态对照为反向标签。关系主表用不具备相应装备的简单反例。同物状态对照单列，仅有一段独立反例视频。异人配对只使用通过审核且有对应正例的实际主体。
6. [intervene.py](src/intervene.py) 三折分别为 O02、P05、S07、R01 各取最多六段有正例的视频，每段每概念只取一对。对未裁剪画面换用另一种问法，替换最高分约 5% 主路位置为当帧组均值，比较随机三次、低分、其他语义、高范数。干预幅度是原始 yes 减 no 的 logit 差减去替换后差值，数值越大表示支持减少。充分性测试同步删除主路和三路 DeepStack，保留所有文本及原始位置坐标。是否与未压缩问答同号衡量模型一致性，不等于标注正确率。
7. [video.py](src/video.py) 整段推理只用完整视频帧、固定问题、冻结方向和配置。每组 405 个视觉位置，按 12 个方向依次取当前最高分的未选位置，循环至预算。每组等预算，保留原顺序和 M-RoPE，解码 KV 地址连续，后续文本延续未压缩坐标。对照为全量、等距、固定种子随机、按主路 L2 范数。没有使用真实事件区间、主体框或异常类别选取视觉位置。此次为语义轮选原型，尚未引入跟踪器和逐对象预算。
8. [transfer.py](src/transfer.py) 用同一批留出正负样本分别评价原模型的局部问答、局部裁剪投影和整图投影。[visuals.py](src/visuals.py) 导出可离线切换的双帧网格与分数页。[export.py](src/export.py) 导出方向矩阵，并核验原图、分组、投影、实际删减位置、提示词和模型输出。

## 结果字段与边界

- `readability.csv`、`localization.csv` 是三折宏平均。原始分折表在 scores。以 same_object_descriptive 命名的行只描述有同物反例的 B 组。
- `interventions.csv` 给出各方向的配对平均降幅、胜出数和按样本重抽的探索性区间。没有校正多个方向的重复检验。不同概念可以来自同一视频。
- `budgets.csv` 比较双帧问题的答案一致率、平均绝对偏差等。视频级策略独立于单问题实验。
- `video_summary.csv` 与 `video_summary_202.csv` 分别对应每组 101 和 202 个视觉位置，实际保留率约 24.94% 和 49.88%。时间是本机单次运行的近似值，编码同一视频只运行一次，多策略共用。总耗时估计为读取与编码、筛选和语言模型时间之和。模型加载不计，生成长度随回答变化。
- `actor_review*.csv` 记录非盲 AI 复核。主体先依衣着、携带物及路线匹配，类别随后比对。严格口径只计能区分且无明显矛盾者，宽松口径另计带问号的可能匹配。多报按额外预测计。count_f1_upper 只比较逐类人数，不能替代身份判定。
- 仅用于内部探索，场景来自同一套官方测试集。初标存在遮挡、定位和属性歧义。四段完整视频特意覆盖难例，不宜用于推断总体准确率或部署性能。

## 完整测试集扩展

[完整实验报告](results/whole/REPORT.md) 和 [离线对照页](results/whole/compare.html) 对应新实验。早期报告仅记录四段试跑。

- 服务器在同一虚拟环境运行 `python -u src/fullrun.py`。它会补齐缺失的未压缩推理，再从整段视频重新计算两档预算和四种策略。生成目录为 `outputs/main/whole/videos`。同一视频的采样、V5 文本、最高 512 个生成 Token、原位置和 DeepStack 同步删减都沿用早期版本。未压缩分支使用单条贪心解码。压缩分支逐请求单独预填充，仅在文本生成阶段将长度相同的请求合批。缓存按样本独立，不用补齐。复核文件为 `pilot_parity.json`。不同批大小的 BF16 舍入可能影响生成文本。批次总用时不可当成单条延迟。
- 六段协议外视频和重复视频 08_0158 都生成了预测。额外视频按场景使用对应留出方向，场景 09 在所有校准池中都没有样本，固定取 B 组。计分仅用 100 段、121 个视频与类别配对、145 个主体及 156 个主体与行为配对。四段试验片另作排除后的敏感性检查。
- 先运行 `python src/whole_score.py --packets` 生成参考摘要，再通过 `python src/whole_review.py` 核对候选。评分和可视化独立于生成。候选按视频、对象描述、具体描述和对象类别的 SHA-256 前缀去重，屏蔽策略名后按哈希排序。没有正确行为交集的条目不可能命中，仍进入预测分母。身份依据为参考表中的上下装、裤长、背包、车辆特征和轨迹。能以多个相符线索或独特特征定位，且无明显冲突的，记为严格匹配。线索不足或有局部冲突但仍有可辨认依据的，记为可能匹配。仅复述动作、与主体明显矛盾或无法区分的，记为未匹配。一个预测对象最多给一个主体，同一主体与类别的重复预测最多计一次。例子 `--grade 01_0014=1a-` 依次表示严格对应 P01、可能对应 P01、未匹配。数字 1 到 4 对应 P01 到 P04，a 到 d 表示可能，V 和 v 表示车辆 B01 的两种置信度。已有 `identity_review.json` 仅适用于对应哈希和原回答。复核属于 AI 辅助匹配，不能充当逐帧人工身份金标准。
- 在服务器运行 `python src/whole_score.py`、`python src/whole_coverage.py` 和 `python src/whole_view.py`。在本地重算时均追加 `--base results/whole`，生成页面另加 `--frames "F:\基于语义的token压缩\shanghaitech-capus\test\frames"`。只做数值复算无需原帧。原回答和位置数组保留在 `videos`。表格采用 UTF-8 BOM。所有统计口径见完整报告。
- 抽样区间对同一批视频成对有放回抽样 10,000 次，以 2.5% 和 97.5% 分位数为界。仅描述视频层面的波动，未校正场景聚类、多重对照和标注误差。对某分组计算宏 F1 时仅平均该组中有真实正例的类别。

