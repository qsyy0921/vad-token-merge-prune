# VAD Token Merge & Prune

研究 Qwen3-VL 的视觉 Token 压缩对校园监控视频异常检测的影响。我们在视觉编码器完成 Patch Merger 后选择视觉 Token（PMV），保留时间和空间位置，再检查模型是否能把行为归到正确的对象。

## 代码入口

| 位置 | 用途 |
| --- | --- |
| [SemVID 代码导览与改动记录](docs/SEMVID.md) | 对照上游实现、校园视频适配和可复核的运行记录 |
| [11 类实验](experiments/semvid_pool_ablation) | 比较空间均值与逐位置匹配，分别开启和关闭 DeepStack |
| [历史 12 类实验](experiments/semvid_campus12) 与 [提示词对照](experiments/campus12_prompt) | 复查包含徘徊的早期实验，和当前 11 类协议分开统计 |
| [DaP](methods/dap) | PMV 语义读出、方向校准、压缩、对象归因、时序与消融实验 |
| [62 个候选语义](methods/dap/dap_62) | 对象、部件、姿态与关系的概念定义、提问和筛样方案 |
| [OCR Heads](https://github.com/sfeucht/ocr/tree/60868b7b1fb9c8151a6cef3dfcbd1ed2b7ccc409) | 通过注意力头读取图像语义的参考实现，尚未接入校园视频评测 |

## 获取代码并核对版本

```bash
git clone --recurse-submodules https://github.com/qsyy0921/vad-token-merge-prune.git
cd vad-token-merge-prune
git submodule status
python3 -B tools/check_semvid.py
```

已经克隆主仓库时，在项目根目录运行 `git submodule update --init --recursive` 即可补齐上游代码。版本检查只需要 Python 3.9 或更新版本和 Git，无需下载权重或调用 GPU。

上游仓库由 [Git 子模块](.gitmodules) 固定到具体提交。校园适配保存在主仓库的 `experiments/` 中。升级 SemVID 时需同步检查三个推理入口的 `PIN`、被调用的方法和消融分支使用的匹配语句。各上游仓库沿用其自身的许可条款。

## 本地数据和模型

在根目录运行 `source ./env.sh` 加载项目相对路径。数据目录沿用项目原有拼写 `shanghaitech-capus`。历史文档中指向旧服务器、原始报告和本地可视化的路径仅适用于配备相应数据的工作区。

| 用途 | 项目内的相对路径 |
| --- | --- |
| 推理帧 | `datasets/shanghaitech-capus/test/frames/<视频编号>/000.jpg` 起，连续编号 |
| 模型 | `models/Qwen3-VL-8B-Instruct/` |
| 默认掩码 | `datasets/shanghaitech-capus/test/mask/{test_frame_mask,test_pixel_mask}/` |
| 复核记录及索引 | `datasets/shanghaitech-capus/test/{reviewed_11,metadata}/` |
| DaP 兼容输入 | `methods/dap/inputs/shanghaitech-campus/` |

当前协议排除徘徊（`loitering`）。107 段测试视频中有 101 段可评分，按内容去重后为 100 段。被排除的片段不当作正常负例。训练集标注留空。官方原始掩码在本地 `test/mask_official/` 留作对照。

主仓库存放源码、提示词、语义定义、划分和推理所需的采样参数。视频、逐帧及对象标注、人工复核表、方向校准样本、模型权重、机器专用调度脚本、预测和评测产物在本地管理。只克隆仓库可以核对代码和版本，完整推理还需要上述模型与图像，评测还需要对应的参考标注和身份复核记录。

## 实验环境

SemVID 校园实验保存的环境为 Qwen3-VL-8B-Instruct、PyTorch 2.14.1+cu130、Transformers 5.19.0，使用 BF16 和 SDPA。DaP 的早期实验环境见 [依赖文件](methods/dap/requirements.txt)。两条实验路线分别维护环境。

已有三组本地结果时，可在项目根目录运行 `python3 -B tools/check_semvid.py --runs`，核对上游版本、推理代码、提示词、分片和逐视频记录。该检查不会改写历史结果。
