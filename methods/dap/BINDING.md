# 人物身份与语义绑定实验

[本轮报告](results/binding/REPORT.md) · [离线逐例查看](results/binding/compare.html)

## 实验分支

1. 同款 Qwen3-VL-8B-Instruct 视觉编码器，主路 PMV 和三路 DeepStack 共同输出。上游代码仍为 Transformers 4.57.1。没有使用其他模型、额外训练数据或外部检测器。当前实验只使用参考人物框提取与选择特征。不能作为无框运行的检测系统。
2. 视觉部分在 CPU 上实际运行，沿用现有完整视频的采样、V5 和旧版 GPU 的选择位置。视觉缓存位于本机 `F:\基于语义的token压缩\qwen3vl8b-vision\pmv_cache`，每个文件对应一个帧对，张量维度为 4 × 405 × 4096。第 0 路是 PMV，随后依次为 DeepStack 8、16、24。权重和大体积缓存不放进压缩包。
3. 完整语言模型、逐路反向传播干预、V5 生成和窗口诊断已提供脚本。本轮没有运行这些模型端步骤。报告里引用的 V5 数值均来自先前输出。

## 复现本地实验

在本项目的根目录下执行。现有独立环境为 `C:\vad\pairwork\visenv`。重建时使用 Python 3.12，CPU 版 torch 2.8.0、torchvision 0.23.0、transformers 4.57.1、safetensors、Pillow 和 numpy。不会加载任何远程推理服务。

```powershell
$py = 'C:\vad\pairwork\visenv\Scripts\python.exe'
$test = 'F:\基于语义的token压缩\shanghaitech-capus\test'
$tower = 'F:\基于语义的token压缩\qwen3vl8b-vision'
& $py -B src/bind_local.py --test-root $test
& $py -B src/bind_visual_cpu.py --test-root $test --root $tower
& $py -B src/bind_analyze.py --root $tower
& $py -B src/bind_diagnostics.py
& $py -B src/bind_gate.py
& $py -B src/bind_view.py --test-root $test --root $tower
& $py -B tests/test_binding.py -v
```

如在新机器上没有视觉塔，可先在空目录执行 `python src/bind_visual_fetch.py --root <目录>`。它只截取 Qwen/Qwen3-VL-8B-Instruct 所有 model.visual 参数的连续字节区间。代码校验 351 个键、文件范围和字节数。使用官方 Hugging Face 仓库，失败时可读同一款 Qwen 模型的 ModelScope 仓库。已存在权重时跳过下载。视觉权重来源与本轮 SHA-256 在 results/binding/visual/vision_source.json。没有下载语言模型权重。

## 复现完整模型端实验

使用原 GPU 项目的独立目录，在已包含上次完整实验的项目副本内运行。同步本轮 src、tests 与 data 新文件，保留旧 outputs/main 与 outputs/next。原服务器的虚拟环境、模型和数据路径说明见 README.md。

```bash
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -B -u src/bind_gpu.py --task all
.venv/bin/python -B src/bind_score.py
```

- 可单独指定 `--task identity`、`--task relations` 或 `--task whole`。默认输出到 outputs/binding。基础校验包括 94 张新标注帧的哈希、抽样位置、V5 正文、DeepStack 层号和原始基线的选择索引。相同输出已存在时整片解码会按文件跳过。若更改代码或参数，请先保留工作副本。
- relations 对 3 个关系问题分别在 3 个折求主路和各 DeepStack 路径的方向。各路单独中心化、标准化并按相同权重合成。替换主路或指定 DS 路径时在目标与对照区域替换等数量、互不重叠的位置，其他路径不动。全部主路方向均与已冻结校准版本比对。不能把主路读出向量直接乘到其他层上。
- whole 在 7 段上用原始 V5 和两个固定预算比较原 75∶25、逐帧框、已知身份、打乱身份和自动关联。原始 PMV、三路 DS、原始位置编码严格共享保留索引，保留非视觉 token。额外在 202 位置预算按最多 12 组、步长 8 组滑窗做独立 V5，`--no-windows` 可关闭。窗口中标签并集和严格匹配主体并集仅估计行为召回上限。实际整片输出仍独立计分。
- 输出身份由 `bind_score.py` 按哈希复用旧复核。出现新描述需屏蔽策略名继续核对，编码沿用 whole_review.py。使用 `--grade` 分批录入，完成后加 `--score` 汇总。窗口的跨段身份并集依赖参考对应，不能当作自动合并已经实现。此部分没有在本轮产生结果。
