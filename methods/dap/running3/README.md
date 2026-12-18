# 三层 PMV 选择器

本实现使用 Qwen3-VL-8B-Instruct，输入为 27 × 15 的 PMV 与按空间位置对齐的 DS8、DS16、DS24。可直接在整段视觉编码完成后调用。没有外部检测器、ReID、跟踪器、光流模型或视频类别先验。输入整段双帧序列，因片内背景与预算分配需要看整段，目前适用于离线推理。

## 接入已有模型

把本目录加入 Python 的导入路径。只需 NumPy 和 PyTorch 即可使用 `selector.py` 与 `layers.py`。下例中 e 为原项目 Engine 实例，ctx 为它的 tokens 函数生成的原始整片上下文。两个权重文件必须属于同一折。独立选择器压缩包的 weights 子目录内提供对应文件。

```python
from selector import EventSelector

pick = EventSelector("weights/fold_A.npz", "weights/probe_A.npz", device=pmv.device)
keep, tracks, traces = pick(
    pmv, [ds8, ds16, ds24], ns=sampled_frame_numbers, fps=source_fps,
    budget=202, method="event"
)
assert keep.sum() == len(sampled_frame_numbers) // 2 * 202
args = e.decoder_input(ctx, pmv, [ds8, ds16, ds24], keep)
```

- pmv 与每个 ds 都是原始的 `[T*405, 4096]` 张量，T 为双帧组数。ns 包含 2T 个采样帧号，fps 为源视频帧率。先按时间再按空间行优先排列，末尾单帧需要补齐。方法提供 event、static、track、eventflat、shift、motion、semantic，预算为 101 或 202。
- keep 是扁平 NumPy 布尔掩码。只裁剪视觉位置，保留原三轴坐标、时间戳和其他文本。切勿把随机投影后的关联描述符当作语言模型输入。
- 本地项目的权重分别位于 results/next/4_expand/fold_A.npz 和 results/running3/probe_A.npz。服务器对应 outputs/next/4_expand 与 outputs/running3。用已有测试视频复核时遵循 data/folds.json 的 held_out_fold。在无关新场景上预先选定一折，不使用答案挑选。
- 独立接口不读取任何视频标注、历史选点或视频 ID。批量对照为了精确对齐历史基线，使用保存过的语义轮选 101/202 索引作回填队列的前缀，保持前缀内部的新排序。两种路径可能因方向分数排序微差而在少量位置上不同。

## 4090 复现

项目根目录为 /root/rivermind-data/experiments/dap_pmv。以下命令复用同一项目的 src、temporal_4090、inputs、configs、data 和 outputs 中的旧权重、原始响应及语义索引。为保留历史结果，在独立副本的空 outputs/running3 目录上复现完整流程。已有结果可直接读，无需重跑。

```bash
source ./env_4090.sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B running3/test_running3.py
python -Bu run_4090.py running3/features.py
python -Bu running3/plan.py
python -Bu run_4090.py running3/infer.py
python -Bu running3/evaluate.py
python -Bu running3/ablation.py
python -Bu running3/intervals.py
python -Bu running3/review3.py
```

特征及推理脚本支持按已有文件续跑。与本次完全一致的输出可沿用 `identity_review.json` 里的复核键，并执行 `python -Bu running3/review3.py --finish`。新预测的描述、标签或路线有变时要重新依据标注复核，脚本会输出待核查的描述键。用 `--mark 键=1 键=a 键=-` 分别表示严格匹配 P01、可能匹配 P01、未匹配。2、3、4 和 b、c、d 依次对应其余人物。V 和 v 对应严格和宽松车辆。复核不影响推理。

## 本地查看

从 C:/vad 打开 dap_pmv/results/running3/explore.html。页面内嵌分数、轨迹、掩码和最终回答，原始 JPEG 路径指向当前电脑的 F 盘数据集。需切换电脑时在本地完整项目内执行 `python -B dap_pmv/running3/viewer.py --frames 数据集目录/test/frames` 重建页面。该页面仅用于复核，参考框与时段不进入选点。

## 验证范围

- 校准与评测都是 ShanghaiTech 测试集内部按场景分折，先前已多次检查该批数据。指标用于探索，仍需独立数据检验。
- 第一层的脚跟、屈膝和摆臂姿态没有足够的独立标签。第二层输出的是自主候选与片内编号。第三层评分负责排序，无法被直接解读成跑步概率。
- 完整 V5 推理比较 100 段的 event_202，另在 7 段跑 5 个中间或基线方案。101 档只比较了选点。完整校准与特征重算开销应和语言模型节约的成本分开报告。
