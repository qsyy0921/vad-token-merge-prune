# 62 个静态视觉语义的 DaP 检索方案

**模型**　Qwen3-VL-8B-Instruct　　**位置**　主路 Post-Merger，进入 LLM 之前　　**版本**　1.0 草案

目标是给每个主路 PMV Token 生成 62 个独立的候选语义分数。视频中的主体、动作经过和异常类别由后续环节判断。本文是提问和校准方案，尚未采集样本、估计方向或运行验证。

## 1. 先看一个容易混淆的例子

以同一块滑板为例，下表是人工判定标准。实际探针是否给出这样的响应，需要独立验证。

| 画面中的事实 | O03 有滑板 | P06 有脚 | R05 人站在板上 | R06 脚搁在板面 |
|---|---|---|---|---|
| 空板单独放在地上 | 是 | 否 | 否 | 否 |
| 人双脚在板旁的地面上 | 是 | 是 | 否 | 否 |
| 人坐在旁边，一只脚搁在板上 | 是 | 是 | 否 | 是 |
| 人双脚踩板站立 | 是 | 是 | 是 | 是 |

每个问题独立取景。O03 的校准中心是完整滑板，P06 的校准中心是脚，R05 保留人与板，R06 保留脚、板和接触边界。缺少脚或板的画面可以作简单对照，但 R06 的关键反例需要脚和板同时清晰可见。仅有遮挡时记为不确定。

## 2. 首批与完整范围

首批 12 项用于跑通四类提问和两种关系尺度。其余 50 项沿用相同的估计方法。两批合计 62 个问题，首批不额外计数。

- **对象**　O01 人、O02 自行车、O03 滑板
- **部件**　P02 躯干、P05 腿、P06 脚（包括鞋）
- **姿态**　S01 身体直立、S02 身体前倾、S07 双腿前后大幅分开
- **空间关系**　R01 人跨坐在自行车上、R05 人站在滑板上、R06 脚踩在滑板板面上

## 3. 准备校准材料

沿用 [DaP 论文第 4 节](https://arxiv.org/html/2611.34515v1#S4) 的闭式读出。论文第 5 节的二分类属性实验使用每概念 16 正、16 负，本文把这个规模作为预算起点。将所有概念都做成是非题、改用 8B 主路、在两帧时间组上读出，均属于本项目的设计选择。

| 题组 | 候选样本来源 | 取景方式 |
|---|---|---|
| O 对象 | [COCO](https://cocodataset.org/#home) 或 [VAW](https://github.com/adobe-research/vaw_dataset) 的训练数据，缺少车型由独立图片补齐 | 目标或易混物置中，保留部分背景与轮廓。正负例尺度相近 |
| P 部件 | [COCO 人体关键点](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-eval.htm) 可帮助定位候选肢体。手、脚、车把、板面等需要额外核对 | 在正负样本中都让被问及的候选部位居中，保留足以辨认归属的上下文 |
| S 姿态 | 上海科技大学校园数据训练视频里的可见人物，外部人物图像补充稀少姿态 | 优先同人、同角度、姿态不同的配对。尤其注意身体朝向和摄像机倾角 |
| R 空间关系 | [HICO-DET](https://umich-ywchao-hico.github.io/) 训练数据的人物与物体框可提供候选，具体接触关系需另行核实 | 对象组合尽量相同，改变空间关系。完整关系保留双方，接触关系保留接触处及其两侧 |

上表列出候选来源，尚未核对各来源的实际可用数量。公开数据原标签只用于找样本，正负状态以本表的可见标准为准。所有 107 段 ShanghaiTech 测试视频及其标注都排除在方向估计之外。独立验证集按原图、视频来源或同一拍摄序列分组隔离，禁止用同段相邻帧凑数。

- 每条概念的目标是 32 个样本，首批 384 条，全部 1,984 条“概念与样本”配对。跨概念允许共享图片。同一概念尽量选取不同个体与场景，正负配对可以共享人物。缺样单独记录。
- 每个校准样本记录来源、原图或视频及帧号、概念 ID、裁剪框、区域掩码、正负或不确定、判定理由。正样本框目标，负样本框同类型的可比较部位或替代物。禁止把负样本区域设为空。
- 示例可先在目标框周围保留约 20% 边距。关系题需容纳全部关键证据，手脚题需看清局部。掩码只用于选择参与估计的主路位置，不绘制在输入图上。优先使用真实可见轮廓，只有粗框的样本另记掩码质量。
- O07 读踏板车型外观，动力来源留作不确定项。S12 与 R18 需要确认两脚。R05 与 R06 可同时成立。S13 可与 S16 同时成立。R15 可以是握手或搭肩。R18 可以是坐着悬脚。单一静态证据不足以认定异常。

## 4. 从 62 个问题获得 62 个方向

1. 每次只提一个问题。用单张校准裁剪图和问题进入官方聊天模板，问题正文见后文。正文后追加一个空格和 `Answer yes or no.`。以 R06 为例，用户文本为 `Is a person's foot resting on the top of the skateboard deck? Answer yes or no.`。
2. 计划在助手回答处预填 `The answer is`，比较紧接着的 ` yes` 和 ` no`，前导空格属于续写。实现时须在真实聊天模板末尾检查两个续写都只新增一个 Token，且前缀分词不变。对不符合的情况统一调整前缀并重新检查，禁止写死词表编号。
3. 冻结 Qwen3-VL。保留正常的三路 DeepStack 输入，估计方向时将其作为常量。只对主路 Merger 输出的 4096 维向量求导，不将四路投影混在一起。该设置回答在原始视觉上下文下主路可读出什么。
4. 令 `d = logit(yes) − logit(no)`。对校准样本 m，在其选区 M 内给每个主路 Token 加同一个微小偏移。这个偏移对应的梯度为 `g_m = sum_{i in M} ∂d/∂x_i`。可直接对差值反传一次。区域内梯度求和，特征取平均，随后对校准样本等权平均。模糊样本跳过，正负样本保持平衡。
5. 缓存 `w_c = mean_m(g_m)` 和 `μ_c = mean_m(mean_{i in M} x_i)`。正负标签帮助选择校准材料，所有样本均计算同一个 yes 减 no 的梯度。忽略论文所述的回答先验项，保留特征中心。方向未通过验证前不加语义置信度标签。

## 5. 在未标记视频中找候选位置

- 使用干净视频及原采样时间，主路 PMV 按原顺序组成 `X[N,4096]`。对任意一个 Token 和概念 c，计算 `s(i,c) = (x_i − μ_c) · w_c`。整批分数为 `X Wᵀ − b`，其中 `b_c = μ_c · w_c`。计算时按行广播 b。可一次获得每个 Token 的 62 个分数。
- 每个概念单独排序。同一 Token 可以同时响应多个概念。选区得分可以取区内 Token 分数均值。对同一个线性方向，这与先平均特征再投影等价。区域平均不能证明多个部位之间形成了新关系。
- 用处理器的 `video_grid_thw` 与帧索引恢复每个主路位置。对每段视频，合并后网格为 `T × (H/2) × (W/2)`，每个时间组关联两个采样帧。记录原始帧对，包含末尾补帧情况。将响应回投至两帧共用网格，不把单个位置误解成精确像素边界。参见 [Qwen3-VL 模型配置](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/blob/main/config.json) 与 [视觉实现](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py#L637-L682)。
- 计划保存 `video_id, token_index, frame_pair, t, row, col, concept_id, score, rank_in_concept`。排名仅用于查看候选，所有分数保留。概念间分值不可直接比较。缺席概念也有排名第一的位置。存在性阈值要在独立数据上确定。
- 推理时不输入类别、掩码、人工框或参考 JSON。全片只需一次视觉编码并应用方向矩阵，无需每条视频问模型 62 次。本步仅输出候选位置，暂不裁剪 Token。

## 6. 逐条提问与选样

下文每条给出主问题正文和校准区域。已展示完整用户问题，JSON 配置将通用的回答指令放在模板中，只拼接一次。区分“明确不成立”和“看不清”，后者不参与正负配平。

### O　对象（11 项）

#### O01　人　· 首批

Is the central subject a person? Answer yes or no.

- **校准区域**　完整人形，从头部到双脚
- **正例**　近处和远处可辨认的人，覆盖不同姿态
- **困难反例**　与人同尺度的竖直标牌、衣架或立柱
- **暂不判定**　人形照片、假人和真人难区分

#### O02　自行车　· 首批

Is the central object a bicycle? Answer yes or no.

- **校准区域**　含车架和前后轮的车体
- **正例**　有骑乘者和无人骑乘的自行车均纳入
- **困难反例**　相近视角的摩托车或其他两轮车
- **暂不判定**　车架和轮组都不可辨

#### O03　滑板　· 首批

Is the central object a skateboard? Answer yes or no.

- **校准区域**　整块板，含可见轮组
- **正例**　空板、手持板、有人脚踩的板
- **困难反例**　同尺度长木条、踏板车底板或长形地砖
- **暂不判定**　仅露出难识别的板边

#### O04　汽车

Is the central vehicle a passenger car? Answer yes or no.

- **校准区域**　车辆主体，含车窗和轮廓
- **正例**　轿车、SUV 等乘用汽车
- **困难反例**　货车或厢式载货车
- **暂不判定**　客货车型不能判明

#### O05　载货机动车

Is the central vehicle a truck or a cargo van? Answer yes or no.

- **校准区域**　驾驶室、载货部分与车轮
- **正例**　有明显货厢或货斗的机动车
- **困难反例**　外形相似的客运面包车或非机动车货车
- **暂不判定**　客货用途和车体结构都无法辨别

#### O06　摩托车

Is the central vehicle a motorcycle with a straddle-style frame? Answer yes or no.

- **校准区域**　车座、车架和轮组
- **正例**　跨骑式摩托车，有人或无人均可
- **困难反例**　自行车、踏板式机动车
- **暂不判定**　看不清车架类型

#### O07　电动踏板车

Does the central vehicle have the body and footboard of a motor scooter? Answer yes or no.

- **校准区域**　车把、踏板区和轮组
- **正例**　具有明显机动踏板车型结构的车辆
- **困难反例**　跨骑式摩托车、普通自行车、无动力滑板车
- **暂不判定**　只能看到人或轮子，无法确认车型

#### O08　婴儿车

Is the central object a baby stroller? Answer yes or no.

- **校准区域**　座舱、推把与车轮
- **正例**　能辨认婴儿座舱的推车，不要求看清乘员
- **困难反例**　购物车或带推把的货车
- **暂不判定**　只见把手或无法判断车体类型

#### O09　立式手推货车

Is the central object an upright hand truck with a load plate at its base? Answer yes or no.

- **校准区域**　竖直车架、底部托板与车轮
- **正例**　直立或倾斜的两轮货运手推车
- **困难反例**　带轮行李箱、平板手推货车或折叠椅
- **暂不判定**　被货物完全遮住车架

#### O10　平板手推货车

Is the central object a flatbed platform cart? Answer yes or no.

- **校准区域**　载货平台、轮组与可见推把
- **正例**　带轮平板手推车，空载和载货均可
- **困难反例**　滑板、购物车或机动车平板货车
- **暂不判定**　平台边界和车轮都不清楚

#### O11　障碍物或栏杆

Is the central object a physical barrier across a path? Answer yes or no.

- **校准区域**　阻挡通行的栏杆或障碍物本体
- **正例**　横杆、矮栏、路障等实体障碍物
- **困难反例**　地面标线、影子或地砖接缝
- **暂不判定**　无法判断是地面图案还是凸起实体

### P　部件（12 项）

#### P01　头部

Is the center of the crop on a person's head? Answer yes or no.

- **校准区域**　头部轮廓，含头发和佩戴的帽子
- **正例**　正面、背面或侧面的头部
- **困难反例**　同一人肩部、手提帽子或相近大小的球
- **暂不判定**　头部完全被遮挡

#### P02　躯干　· 首批

Is the center of the crop on a person's torso? Answer yes or no.

- **校准区域**　肩线至髋部之间的躯干
- **正例**　不同上衣和朝向的人体胸腹或背部
- **困难反例**　同一人的手臂、大腿或背包局部
- **暂不判定**　躯干轮廓被物品完全遮住

#### P03　手臂

Is the center of the crop on a person's upper arm or forearm? Answer yes or no.

- **校准区域**　从肩到腕的手臂部分
- **正例**　长袖或短袖下的上臂、前臂
- **困难反例**　同一人的小腿、躯干、手掌
- **暂不判定**　手臂和躯干完全重叠

#### P04　手

Is the center of the crop on a person's hand? Answer yes or no.

- **校准区域**　手掌与手指
- **正例**　空手和握物的手
- **困难反例**　仅见前臂、袖口、独立把手
- **暂不判定**　手掌被遮住，无法定位

#### P05　腿　· 首批

Is the center of the crop on a person's leg between the hip and the ankle? Answer yes or no.

- **校准区域**　髋部至踝部之间的腿部
- **正例**　长裤、短裤等不同穿着的腿部
- **困难反例**　相似朝向的手臂或车架杆
- **暂不判定**　腿部完全被裙摆或遮挡物覆盖

#### P06　脚（包括鞋）　· 首批

Is the center of the crop on a person's foot or the shoe they are wearing? Answer yes or no.

- **校准区域**　脚部或脚穿的鞋
- **正例**　走路、站立、骑车或踩板时的脚
- **困难反例**　同一场景中的板面、小腿或未穿着的鞋
- **暂不判定**　鞋和板面无法分开辨认

#### P07　膝盖

Is the center of the crop on a person's knee? Answer yes or no.

- **校准区域**　大腿与小腿相连的膝关节
- **正例**　屈膝或伸直时可辨认的膝部
- **困难反例**　同一条腿的大腿中段、小腿或肘部
- **暂不判定**　衣物或遮挡导致关节位置无法判明

#### P08　车轮

Is the center of the crop on a vehicle wheel? Answer yes or no.

- **校准区域**　轮胎和轮毂区域
- **正例**　自行车、机动车、推车的轮组
- **困难反例**　井盖、环形标志或相近的圆形物
- **暂不判定**　仅见一段无法归属的弧线

#### P09　车把

Is the center of the crop on the handlebars of a two-wheeled vehicle? Answer yes or no.

- **校准区域**　车把握柄和横杆
- **正例**　自行车或摩托车把手，含有人握和无人握
- **困难反例**　车架横杆、货车推把或栏杆
- **暂不判定**　握柄与手无法区分

#### P10　自行车踏板

Is the center of the crop on a bicycle pedal? Answer yes or no.

- **校准区域**　曲柄末端可见的脚踏板
- **正例**　自行车脚踏板，含空踏板和部分可见的踩踏状态
- **困难反例**　车轴、曲柄中段或邻近鞋尖
- **暂不判定**　踏板被鞋完全遮住

#### P11　滑板板面

Is the center of the crop on the deck of a skateboard? Answer yes or no.

- **校准区域**　板面中部，保留少量板缘上下文
- **正例**　可见板面，覆盖有脚和无脚情况
- **困难反例**　同一滑板的轮、板旁路面或鞋面
- **暂不判定**　板面不可见，只能看到轮子

#### P12　推车把手

Is the center of the crop on the handle of a cart or stroller? Answer yes or no.

- **校准区域**　推拉把手可握持的部分
- **正例**　婴儿车或货运推车的握把
- **困难反例**　车架其他横杆或自行车车把
- **暂不判定**　握把完全不可见

### S　姿态（18 项）

#### S01　身体直立　· 首批

Is the person's torso upright? Answer yes or no.

- **校准区域**　肩、髋与躯干，保留地面方向
- **正例**　站立或坐下时，躯干接近竖直
- **困难反例**　同一视角中躯干明显前倾或侧倾
- **暂不判定**　模糊或相机倾斜使竖直方向不明

#### S02　身体前倾　· 首批

Is the person's upper body leaning forward from the hips? Answer yes or no.

- **校准区域**　肩线、躯干、髋部，保留朝向线索
- **正例**　相对身体朝向，肩部明显位于髋部前方
- **困难反例**　同样场景与物体下直立或后仰的人
- **暂不判定**　只有头低下，无法看清肩髋朝向

#### S03　身体后仰

Is the person's upper body leaning backward from the hips? Answer yes or no.

- **校准区域**　肩线、躯干与髋部
- **正例**　侧视下肩部相对髋部向身体后方偏移
- **困难反例**　身体直立或仅头部向后仰
- **暂不判定**　无法判明身体的前后方向

#### S04　身体侧倾

Is the person's torso tilted toward one side of their body? Answer yes or no.

- **校准区域**　双肩、腰线与髋部
- **正例**　躯干向本人左侧或右侧斜倾
- **困难反例**　身体前倾但没有向侧方倾斜
- **暂不判定**　相机透视导致前倾和侧倾无法区分

#### S05　躯干接近水平

Is the person's torso nearly parallel to the ground? Answer yes or no.

- **校准区域**　肩至髋的轴线与地面参照
- **正例**　水平躺卧或深度弯腰，躯干近水平
- **困难反例**　倾斜但躯干仍明显偏竖直
- **暂不判定**　肩髋或地面方向不可见

#### S06　蹲伏姿态

Is the person in a crouched posture? Answer yes or no.

- **校准区域**　躯干、髋、膝、踝组成的整体
- **正例**　臀部低且膝部弯曲的蹲伏姿态
- **困难反例**　坐在椅上、躺地或站直弯腰
- **暂不判定**　看不到下肢或臀部与支撑物

#### S07　双腿前后大幅分开　· 首批

Are the person's legs spread far apart in a front-to-back stride? Answer yes or no.

- **校准区域**　双髋至双脚，保留身体朝向
- **正例**　迈大步时一条腿在前，另一条腿明显在后
- **困难反例**　双腿左右分开站立、小步或并腿
- **暂不判定**　双腿重叠或身体的前后方向无法判断

#### S08　单膝抬高

Is one of the person's knees raised well above the other? Answer yes or no.

- **校准区域**　髋部与两膝
- **正例**　其中一膝明显高于另一膝
- **困难反例**　两膝高度接近或只有脚跟抬起
- **暂不判定**　其中一膝不可见

#### S09　双膝弯曲

Are both of the person's knees bent? Answer yes or no.

- **校准区域**　大腿、双膝与小腿
- **正例**　双膝均有清晰弯折
- **困难反例**　仅一膝弯曲或双腿伸直
- **暂不判定**　第二条腿不可辨

#### S10　单腿向后伸展

Is one of the person's legs extended behind the body? Answer yes or no.

- **校准区域**　髋、腿和脚，保留躯干朝向
- **正例**　一条腿向身体后方明显伸出
- **困难反例**　腿向前伸或脚位于髋部下方
- **暂不判定**　身体前后方向不明

#### S11　单腿向前伸展

Is one of the person's legs extended in front of the body? Answer yes or no.

- **校准区域**　髋、腿和脚，保留躯干朝向
- **正例**　一条腿明显向身体前方伸出
- **困难反例**　只抬膝但小腿向下、腿部向后伸
- **暂不判定**　身体朝向被遮挡

#### S12　单脚着地

Is exactly one of the person's feet touching the ground? Answer yes or no.

- **校准区域**　两脚和可见支撑地面
- **正例**　一脚着地且另一脚明确离开地面
- **困难反例**　两脚着地或双脚均离地
- **暂不判定**　一脚被遮挡或地面接触点不明

#### S13　双臂向前伸展

Are both of the person's arms extended in front of the body? Answer yes or no.

- **校准区域**　双肩至双手，保留身体朝向
- **正例**　双臂均向前伸出，可含握车把或空手
- **困难反例**　一臂在前、一臂在后，或两臂侧展
- **暂不判定**　只能看清一只手臂

#### S14　单手高于肩部

Is at least one of the person's hands above shoulder height? Answer yes or no.

- **校准区域**　肩、手臂和手
- **正例**　至少一只手高于肩线，包括双手举起
- **困难反例**　手停在胸前、与肩齐平或低于肩部
- **暂不判定**　手与肩的位置关系不明确

#### S15　单臂向后伸展

Is at least one of the person's arms extended behind the torso? Answer yes or no.

- **校准区域**　肩、肘、手，保留躯干朝向
- **正例**　至少一条手臂向后伸出
- **困难反例**　手臂自然下垂或只向前伸
- **暂不判定**　朝向不可判或手臂被完全遮挡

#### S16　单臂向前伸展

Is at least one of the person's arms extended in front of the torso? Answer yes or no.

- **校准区域**　肩、肘、手，保留躯干朝向
- **正例**　至少一条手臂向前伸出，包括双臂前伸
- **困难反例**　手臂收在胸前、后伸或向两侧展开
- **暂不判定**　上臂与身体重叠且看不到前臂

#### S17　双臂向两侧展开

Are the person's arms spread out to opposite sides of the body? Answer yes or no.

- **校准区域**　躯干、双肩及双臂
- **正例**　两臂向身体左右两侧分开
- **困难反例**　双臂前伸或一臂举起一臂下垂
- **暂不判定**　透视使双臂的展向不可判

#### S18　手臂前后分布

Is one arm in front of the torso and the other behind it? Answer yes or no.

- **校准区域**　双肩、双臂与躯干侧面
- **正例**　一臂在前，一臂在后
- **困难反例**　两臂均在前或一起下垂
- **暂不判定**　任一手臂或前后方位无法确认

### R　空间关系（21 项）

#### R01　人跨坐在自行车上　· 首批

Is the person seated astride the bicycle? Answer yes or no.

- **校准区域**　人和自行车的联合区域，含髋、座和两腿
- **正例**　髋部在车座上且两腿分处车架两侧
- **困难反例**　同一类车旁站立扶车，双脚在车身同侧
- **暂不判定**　遮挡使坐姿、跨坐和站在旁边无法区分

#### R02　手握车把

Is the person gripping a handlebar of the two-wheeled vehicle? Answer yes or no.

- **校准区域**　手、握柄及手把相接区域
- **正例**　至少一只手明显环握自行车或摩托车车把
- **困难反例**　手靠近握柄但留有空隙，或手搭在车座上
- **暂不判定**　手和车把严重重叠且无法判断是否握持

#### R03　脚踩自行车踏板

Is the person's foot resting on a bicycle pedal? Answer yes or no.

- **校准区域**　脚、踏板及曲柄连接处
- **正例**　至少一只脚落在可见的自行车踏板上
- **困难反例**　人脚落地且邻近空踏板
- **暂不判定**　踏板被完全遮住，只能根据骑姿推测

#### R04　人跨坐在摩托车或踏板车上

Is the person seated astride a motorcycle or motor scooter? Answer yes or no.

- **校准区域**　骑乘者髋部、座垫、双腿与车体
- **正例**　人骑坐在摩托车或踏板车座垫上
- **困难反例**　人站在同类车边或一旁扶车
- **暂不判定**　骑坐与倚靠难区分

#### R05　人站在滑板上　· 首批

Is the person standing on a skateboard? Answer yes or no.

- **校准区域**　全身和整块滑板的联合区域
- **正例**　清楚呈现站在板上的支撑姿态，可屈膝
- **困难反例**　人坐在旁边把脚搁在板上，或人手拿滑板
- **暂不判定**　上下板瞬间无法判断是否以板支撑站立

#### R06　脚踩在滑板板面上　· 首批

Is a person's foot resting on the top of the skateboard deck? Answer yes or no.

- **校准区域**　脚、板面及二者接触处
- **正例**　至少一只脚与板面上侧明确接触，坐着搁脚也算
- **困难反例**　脚落在板旁或悬在板上方，有可见间隙
- **暂不判定**　只见遮挡重叠，不能确认脚是否落在板面

#### R07　人位于推车后方

Is the person behind the cart on its handle side? Answer yes or no.

- **校准区域**　全身与车体，保留把手位置
- **正例**　人位于有推把的后侧，是否握把均可
- **困难反例**　同一推车前侧或侧方的人
- **暂不判定**　无明确前后方向的对称车

#### R08　手握推车把手

Is a person's hand gripping the handle of a cart or stroller? Answer yes or no.

- **校准区域**　手、推把及接触处
- **正例**　货运推车或婴儿车的把手被手握住
- **困难反例**　手靠近推把但存在间隙，或手落在车身别处
- **暂不判定**　只见手臂连到车后，握持处不可见

#### R09　推车上载有货物

Is cargo resting on the cart's load platform? Answer yes or no.

- **校准区域**　货物、载物平台及连接处
- **正例**　货物落在货车平台或托板上
- **困难反例**　人手提货物经过车旁，或货物在地面上
- **暂不判定**　载物平台的支撑关系不明

#### R10　人手扶婴儿车

Is a person's hand holding the handle of a baby stroller? Answer yes or no.

- **校准区域**　手、推把及可辨识的婴儿车座舱
- **正例**　手扶婴儿车把，车型和手部关系均可见
- **困难反例**　人站在婴儿车旁未握把，或人握货车把手
- **暂不判定**　婴儿车外形或手部接触有一项难以判断

#### R11　手中持有物体

Is a person holding a separate portable object in their hand? Answer yes or no.

- **校准区域**　手、独立物品和接触处
- **正例**　手里拿球、瓶、袋等可分离的小物品
- **困难反例**　手与物体间有明显空隙，或手握固定车把
- **暂不判定**　无法判断小物是否与手连接

#### R12　手部附近存在与手分离的物体

Is there a small object near the hand with a visible gap between them? Answer yes or no.

- **校准区域**　手、附近物品及两者间隙
- **正例**　距手约一前臂长度内有独立物品，与手明显分开
- **困难反例**　物品仍握在手中，或附近没有物品
- **暂不判定**　模糊或遮挡导致间隙不可见

#### R13　两人彼此靠近

Are the two people within arm's reach of each other? Answer yes or no.

- **校准区域**　两人身体及两人间隙
- **正例**　两人处于同一空间层次且相距约一臂以内
- **困难反例**　两人在画面投影相邻但实际前后相距远
- **暂不判定**　深度关系或尺度不明确

#### R14　手臂伸向另一个人

Is one person extending an arm toward the other person? Answer yes or no.

- **校准区域**　起始者肩臂、手及对方身体
- **正例**　一人手臂伸向对方，接触与否均可
- **困难反例**　两人靠近而手臂伸向其他方向
- **暂不判定**　不清楚手臂属于谁

#### R15　手与另一人的身体接触

Is one person's hand touching the other person's body? Answer yes or no.

- **校准区域**　一人手部、另一人身体和接触处
- **正例**　手部明确接触另一人，包括握手或搭肩
- **困难反例**　手在对方身体前方经过但留有空隙
- **暂不判定**　两人前后重叠且接触点不可辨

#### R16　脚与另一人的身体接触

Is one person's foot in contact with the other person's body? Answer yes or no.

- **校准区域**　一人脚部和另一人身体接触处
- **正例**　一人的脚或所穿的鞋触到另一人的身体
- **困难反例**　抬腿靠近对方但有清晰空隙
- **暂不判定**　无法确认腿脚归属或接触点

#### R17　抓住另一人的身体或衣服

Is one person gripping the other person's body or clothing? Answer yes or no.

- **校准区域**　抓握的手、被抓握的肢体或衣物
- **正例**　手明确握住他人手臂或抓紧对方衣物
- **困难反例**　手掌贴着对方但没有抓握
- **暂不判定**　手指、衣料、接触形态均不可辨

#### R18　双脚离开地面

Are both of the person's feet visibly clear of the ground? Answer yes or no.

- **校准区域**　双脚与地面参照
- **正例**　双脚和地面间均有可见空隙，坐姿悬脚也算
- **困难反例**　至少有一只脚明确着地
- **暂不判定**　地面不可见或其中一脚被遮挡

#### R19　身体躯干与地面接触

Is the person's torso in contact with the ground? Answer yes or no.

- **校准区域**　躯干与地面接触边界
- **正例**　胸、腹、背或身体侧面贴地
- **困难反例**　蹲伏、双手撑地或身体接近地面但仍有间隙
- **暂不判定**　无法区分地面与其他支撑面

#### R20　人体位于障碍物上方

Is the person's body directly above the top of the barrier? Answer yes or no.

- **校准区域**　人体、障碍物上沿和对应空间
- **正例**　身体悬于或跨在障碍物正上方
- **困难反例**　人站在栏杆后方，只有上半身高出栏杆
- **暂不判定**　透视遮挡导致人和障碍物的相对位置不明

#### R21　双腿位于障碍物两侧

Are the person's legs on opposite sides of the barrier? Answer yes or no.

- **校准区域**　双腿、髋部和障碍物边界
- **正例**　一条腿在障碍物一侧，另一条腿在另一侧
- **困难反例**　双腿同侧，只是栏杆在画面中穿过两腿之间
- **暂不判定**　任一腿或障碍物边界不可见

## 7. 11 类行为的语义索引

此索引只用于检查题库覆盖面。各行所列语义允许缺失或重叠，不构成判定规则。S01 身体直立用作跨场景姿态对照。

| 行为标签 | 相关概念编号 |
|---|---|
| `bicycle` | O01、O02、P04、P06、P08、P09、P10、S02、R01、R02、R03 |
| `running` | O01、P02、P03、P05、P06、P07、S02、S07、S08、S10、S11、S12、S18、R18 |
| `skateboarding` | O01、O03、P05、P06、P11、S02、S09、S10、S12、S17、R05、R06 |
| `jumping` | O01、O11、P05、P06、P07、S06、S07、S08、S09、S17、R18、R20、R21 |
| `car` | O04、O05、P08 |
| `fighting` | O01、P03、P04、P05、P06、S03、S11、S14、S16、R13、R14、R15、R16、R17 |
| `motorcycle` | O01、O06、O07、P04、P08、P09、S02、R02、R04 |
| `falling` | O01、P01、P02、S03、S04、S05、S06、R19 |
| `throwing` | O01、P03、P04、S14、S15、S16、R11、R12 |
| `stroller` | O01、O08、P04、P08、P12、S13、R07、R08、R10 |
| `hand_truck` | O01、O09、O10、P04、P08、P12、S02、S13、R07、R08、R09 |

## 8. 后续验证边界

本阶段的输出是问题、校准计划与候选检索定义。后续五项验证依次检查能否读取、能否定位到相关区域、能否排除易混因素、干预能否选择性改变模型判断、仅保留候选能否支持完整对象级输出。DaP 分数不能替代其中任何一项。
