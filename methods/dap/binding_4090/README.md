# RTX 4090 对象级绑定验证

本次使用同一台机器的 Qwen3-VL-8B-Instruct 和 DeepStack。完整结果位于服务器项目的 `outputs/binding/`，在本地结果包中对应 `results/binding/gpu/`。打开 `REPORT.md` 和 `compare_4090.html` 可离线查看表格、同一双帧的两套网格、V5 文本及复核。交互页内含 94 张原图，不需要联网。

## 范围

- 在原 7 段多行为视频中，身份检索比较同一时刻组中至少两人都能在另一时刻找到的情况，252 次查询按视频等权。另有 24 个原有诊断查询。身份重新读取了 59 组帧对，原 CPU 的 94 组还包含其他分析所用帧对。
- 关系使用 23、8、3 组自行车、滑板、脚部对照，独立于 7 段整片实验。在每组对照上分别执行 PMV、DS8、DS16、DS24、三路 DS、四路联合的目标与对照分支替换。两侧的干预位置数量相等，且不重叠。
- 整片主实验为 7 段 × 7 策略 × 2 预算，共 98 份输出。另有每段两套 4090 重选基线和单套不压缩结果，共 21 份。34 个滑窗以 202 位置预算分别运行 3 种策略，共 102 份。所有整片策略对同一视频复用一次视觉编码，单独预填充，相同长度成批解码。压缩只删除视觉位置，原始位置编码、非视觉 Token 和三路 DeepStack 保持同步。
- 只有参考框出现的 47 个帧对会做对象引导改动。自动关联按外观特征在参考候选框之间匹配，未读取参考身份编号来选点。所有分支仍需候选框。打乱对照旋转可用历史原型，只有一个原型时无从打乱。
- 窗口解码复用整片上选择的掩码片段，保留原视频时间戳，语言上下文重新开始。参考身份并集依赖复核结果，不作为自动关联的成功率。时间约束另外使用事件帧区间与实际采样帧相交的规则。

## 先核验

在 4090 的现有项目目录下，已激活的环境有独立 `.venv`，并复用系统 PyTorch。下面只重新计分和生成派生文件。原模型输出不变。

```bash
cd /root/rivermind-data/experiments/dap_pmv
source ./env_4090.sh
python -B binding_4090/audit.py
python -B binding_4090/report.py
python -B binding_4090/viewer.py
```

在本地项目中，前三个脚本都支持 `--local`，可以用安装了 NumPy 与 Pillow 的 Python 读取结果包。交互页已经生成，重新生成时需加 `--frames` 并指向测试帧目录。结果包不包含大模型权重、完整视频、视觉缓存、全部服务器中间投影和虚拟环境。模型重跑使用服务器项目。

## 在独立项目副本中重跑

保留原有 `outputs/main`、`outputs/next`、输入、权重和环境，用空的 `outputs/binding` 开始。切勿把未复核的新答案与旧评分混用。在项目副本内依次执行下列命令。

```bash
source ./env_4090.sh
mkdir -p outputs/binding
python -Bu run_4090.py src/bind_gpu.py --task identity
python -Bu run_4090.py binding_4090/relations_4090.py
python -Bu run_4090.py binding_4090/whole_4090.py
python -B src/bind_score.py --limit 7
```

原来的 `src/bind_gpu.py --task relations` 在跨卡方向一致性断言上停止，日志保留于 `logs/relations.log`。新入口将旧设备与同设备的检验分开，保留原 0.99 标准并单列旧方向结果。每个校准样本都重新单路反传，与联合求导所得主路对比，再按视频和折聚合。旧方向只用于附加读出比较，目标干预直接使用模型给出的四路特征。历史选点冻结为 replay，4090 在本批特征上按相同规则重算为 native。复用前检查视频、折、V5 哈希、帧号和预算。

新增答案需按原 `whole_review.py` 的编码表核对。按视频运行 `python -B binding_4090/review.py 视频编号`，输出只显示参考人物、按哈希排序的候选条目与动作。复核后用 `视频编号=代码串` 作为参数写入，数字 1 至 4 为严格匹配，a 至 d 为可能匹配，短横线表示未匹配。旧复核按视频、描述、具体描述和标签哈希复用。身份判断属于助手辅助核对，可靠性限于已有文本和参考标注。完成后运行上面的核验命令。

## 读取证据

- `analysis/audit.json` 记录 221 份输出的掩码、帧号、结构和重复输入核验。
- `analysis/calibration.csv` 对比 9 个跨卡及同卡方向，`binding_summary.csv` 含当前与旧 PMV 读出，`analysis/effects_paired.csv` 比较干预效应。
- `whole_summary.csv`、`whole_paired.csv`、`analysis/extra_paired.csv`、`analysis/strict_sensitivity.csv` 为整片主结果、配对和小样本检查。
- `analysis/multi_attribution.csv` 和 `analysis/window_temporal.csv` 分别给出逐人错误与有时间约束的窗口结果。
- `videos/` 与 `windows/` 中同名 JSON 和索引数组可对照复查。时间字段不含全部数据准备或评分开销，不能直接转换为端到端加速比例。

