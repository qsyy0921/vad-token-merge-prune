# SemVID 代码导览与校园实验改动

## 拉取后的核对

初次纳入本项目版本管理时，`baseline/semvid` 的 Git 历史来自 [JiaqiLi404/TEC 的 1152adb225ef](https://github.com/JiaqiLi404/TEC/tree/1152adb225efeb049e2cff1734ff3f3bb975beb7)。目录名沿用 `semvid`。仓库首页介绍 TEC 与 CoverFold，SemVID 有[单独说明](https://github.com/JiaqiLi404/TEC/blob/1152adb225efeb049e2cff1734ff3f3bb975beb7/SemVID.md)。

对照最初克隆的提交，228 个受版本管理文件的内容和可执行位均一致。没有额外提交、暂存修改或未跟踪文件。三组校园实验均在主仓库的 `experiments/` 实现，加载时核对上游提交和两个关键文件的 Git 对象 ID。

## 如何读上游代码

以下路径以 `baseline/semvid/` 为起点。

| 文件或目录 | 读代码时关注的内容 |
| --- | --- |
| `SemVID.md`、`docs/` | 论文任务、安装、基准数据、评测与分析。原视频时序定位任务根据查询预测事件的起止时间 |
| `configs/SemVID/` | 组合数据集、模型和方法配置。Qwen3-VL 有 4B 与 8B 的 Charades 和 ActivityNet 设置 |
| [默认选择参数](https://github.com/JiaqiLi404/TEC/blob/1152adb225efeb049e2cff1734ff3f3bb975beb7/configs/_base_/methods/semvid_qwen3.py) | 默认保留 12.5%，预算中语义权重 0.7，对象比例参数 0.6，MMR 参数 0.9 |
| [Qwen3-VL 实现](https://github.com/JiaqiLi404/TEC/blob/1152adb225efeb049e2cff1734ff3f3bb975beb7/src/models/models/modeling_qwen3_vl_semvid.py#L2133-L2766) | 查询向量、预算分配、组内选点与原始位置 |
| `src/models/models/` | 同时提供 Qwen3-VL 的 FastVID、VisionZip 等对照实现 |
| `tools/evaluate.py`、`analysis/`、`tests/` | 上游评测入口、证据指标、配置与其他测试 |
| `src/tec/selection/semvid_v1.py` | TEC 统一评测接口中的 SemVID 适配，校园实验直接使用上表的 Qwen3-VL 实现 |

## 从一段视频到对象级答案

1. **取图与编码。** [11 类推理入口](../experiments/semvid_pool_ablation/infer.py) 按约 4 FPS 跨整段均匀取样，首尾都取。奇数张时重复末帧。输入缩放为 864 × 480，视觉编码器对每两帧输出 27 × 15 个 PMV，每个 4096 维，并返回第 8、16、24 层对齐特征。
2. **准备查询。** `get_selector()` 从固定版本的模型类中提取六个方法。用英文类别名拼成选择查询，调用 `_compute_query_embedding` 得到文本 Token 向量。11 类运行记录中有 26 个查询 Token。完整中文提示词交给生成模型。选择器不读取每段视频的真值标签。
3. **分配预算。** `_semantic_prune_video_region` 先计算双帧组和查询的相关性，用相邻组特征变化估计运动强度，再按整数预算分配保留数量。同一片段内各双帧组的预算权重为 0.7 × 非负语义相关性 + 0.3 × 运动强度。校园实验在整段视频保留约 10% 的 PMV，每组至少保留一个位置。每组实际数量可以不同。
4. **选择位置。** 上下文位置代表场景，对象位置按文本相关性和 MMR 兼顾覆盖与多样性，运动位置利用同一空间位置的跨组变化。输出角色和索引，按原顺序送入解码器。这里的 object 是一类选点用途，不等价于已经识别出具体的人或身份。
5. **生成和计分。** 保留原始时间戳和多维位置编码。每组选点做一次关闭和一次开启 DeepStack 的配对解码，开启时三路特征使用相同的 PMV 索引。生成 JSON，分别检查类别、对象身份与动作。掩码只用于 [事后覆盖率分析](../experiments/semvid_pool_ablation/coverage_masks.py)。

## 三组实验改了什么

| 目录 | 选择器和提示词 | 输出设置 |
| --- | --- | --- |
| [semvid_campus12](../experiments/semvid_campus12) | 复用上游选择函数，接入 Qwen3-VL-8B-Instruct 与 12 类校园提示词 | `semvid`、`semvid_ds` |
| [campus12_prompt](../experiments/campus12_prompt) | 推理脚本与上一组逐字节相同。精简生成提示词的类别定义，保持英文选择查询一致 | 同上 |
| [semvid_pool_ablation](../experiments/semvid_pool_ablation) | 使用去掉徘徊的 11 类协议。对照空间均值和逐位置打分，并记录每组的相关性 | `mean`、`mean_ds`、`patch`、`patch_ds` |

上游这个 Qwen3-VL 剪枝分支在调用语言模型时传入空的 DeepStack 特征。校园实验自行组织压缩后的输入与解码过程，便于在相同位置上比较 DeepStack 开关。上游完整评测流程与校园的对象级评测有不同任务、提示词和预算，不能直接比较指标。

### 11 类实验唯一的选择算法消融

对第 t 个双帧组，令 xᵢ 为该组第 i 个 PMV，qⱼ 为第 j 个查询 Token。对每个 qⱼ 计算一个分数，再取最高两个查询 Token 分数的均值。

| 设置 | 每个查询 Token 的分数 |
| --- | --- |
| mean | 先对组内 405 个 PMV 求均值，再计算该均值与 qⱼ 的余弦相似度 |
| patch | 先计算每个 xᵢ 与 qⱼ 的余弦相似度，再取 405 个位置中的最大值 |

[适配脚本](../experiments/semvid_pool_ablation/infer.py) 在内存中替换相关性计算，并保存 `frame_trace` 用于核查。两路共享原始 PMV、分段依据、运动能量、上下文特征和组内选点规则。预算改变后，最终保留的位置仍可能不同。该操作不会重写上游文件或重训 Patch Merger。

## 复核方式与边界

- `python3 -B tools/check_semvid.py` 对比主仓库固定的子模块版本、上游工作区、选择器文件以及三个推理入口的版本常量。
- 添加 `--runs` 后还会读取各实验的 `run/config0.json`、`run/config1.json`、逐视频 JSON 与 NPZ。首次检查覆盖 6 份配置、3 × 107 份视频记录。检查包括脚本和提示词散列、配置签名、视频归属、答案设置和索引文件完整性。它不能证明预测内容正确。
- 已有推理记录时，`--out` 请使用单独的输出目录以保留旧结果。评分前确认参考标签与实验版本一致。11 类实验的评分需要本地 `reference11.json` 及身份复核文件。历史 12 类实验含徘徊。
