# Diff FPV 无限赛道 AI

游戏的[主线权重](../models/main/pilot.ts)来自 `speed60-turn` 第 400 次更新。观战、同场竞速、追逐及单速度评测默认输入 **10 m/s**。同一组参数支持 3–20 m/s 的速度指令，竞速和追逐界面限定为 4–10 m/s。

## 变速策略训练与评测

在仓库根目录运行命令。训练需要 NVIDIA GPU、CUDA Toolkit、CMake、支持 CUDA 的 PyTorch、NumPy 和 PyYAML。可用环境变量 `FPV_PYTHON` 指定解释器。训练不需要 SDL 窗口。

```bash
# 直接观战，或评测随项目提供的主线模型
./run.sh --ai
./train.sh --speed-eval
./train.sh --speed-eval --seconds 180 --batch 64 --output build/main-10mps.json

# 同一批赛道上比较不同速度，或在一次飞行中依次变速
./train.sh --speed-eval --speeds 4 7 10 --seconds 180 --batch 64
./train.sh --speed-eval --sequence --speeds 5 9 5 --seconds 25

# 检查环境，并按默认课程从随机初始化开始训练
./train.sh --test
./train.sh --output runs/my-pilot

# 评测检查点和导出的模型
./train.sh --eval runs/my-pilot/best.pt
./train.sh --eval runs/my-pilot/best.pt --target-speed 8
./train.sh --speed-eval runs/my-pilot/pilot.ts --speeds 4 7 10
./run.sh --policy runs/my-pilot/pilot.ts

# 从最近检查点继续，500 是包含已完成更新在内的总次数
./train.sh --resume runs/my-pilot/last.pt --iterations 500 --output runs/continued
```

默认读取 [config/train.yaml](../config/train.yaml)，镜头水平视场角 105°、上仰 15°。可以用 `--config FILE` 指定训练配置，或用 `--flight local.yaml` 覆盖相机、动力学和随机赛道参数。续训和检查点评测直接使用检查点内的配置。每次训练写入新目录，省略 `--output` 时自动用时间戳命名。训练不会覆盖 [models/main](../models/main)。

## 网络与物理

[CNNPilot](cnn_mlp.py) 每帧接收四个张量，B 为并行环境数。

| 输入 | 形状 | 含义 |
| --- | --- | --- |
| rotation | B × 3 × 3 | 机体到世界的旋转矩阵 |
| history | B × 5 × 4 | 最近 5 步 CTBR 指令，按时间从早到晚排列 |
| depth_m | B × 18 × 32 | 单帧光轴深度，单位米 |
| target_speed | B | 沿赛道 X 轴的期望前进速度，单位 m/s |

[CUDA 相机](batch.cu)在 64 × 36 网格采样，每个 2 × 2 区域取最小深度。网络将深度逐像素变换为 `1 − clamp(depth, 0, 25) / 25`，经三层卷积和池化得到 192 维视觉特征。姿态、历史指令和速度指令经 MLP 得到另一个 192 维向量。拼接后的 MLP 直接输出总推力和三轴角速度，上限分别为 24 N 和 2.5 rad/s。速度特征沿用训练时的 `(target_speed - 5) / 5`，其中 5 是第一阶段的归一化中心。

[动力学](physics.py)和策略都以 60 Hz 运行，每个控制周期积分一次。梯度通过动力学和指令历史传播。深度渲染、扫掠椭球碰撞和过门判定不求导。门的位置、速度真值等只用于仿真和损失计算，网络没有教师动作或额外控制器。

## 三阶段可微课程

| 阶段 | 默认更新次数 | 任务 |
| --- | ---: | --- |
| [定速进门](approach.py) | 3,000 | 5 m/s，从带随机姿态和位置扰动的空中状态开始，每批 384 个样本，闭环飞行 9 步 |
| [变速进门](approach.py) | 7,200 | 每个样本均匀采样 3–20 m/s，扩大横滚范围，按速度调整前视时间，继续训练 9 步短轨迹 |
| [连续穿门](rollout.py) | 400 | 每批 128 条随机赛道，各自采样速度指令。75% 从弯道中起飞，25% 从起点静止释放 |

前两阶段根据仿真状态计算速度误差、横向偏移、高度偏差、侧滑和角速度代价。第三阶段每次展开 300 步，每个 BPTT 窗口长 50 步、步长 25 步，共 11 个窗口。重叠部分保留梯度上下文，标量损失只计一次。碰撞或漏门当步仍计入损失，后续帧屏蔽。所有窗口累积梯度后再更新一次参数。默认启用 CUDA Graph，可用 `--eager` 调试。

[连续穿门损失](loss.py)按存活帧加权平均，包含预测过门偏移（2.0）、超出安全门洞的惩罚（5.0）、相对速度误差（2.0）、近地惩罚（3.0）、机身倾斜（0.04）、指令变化（0.04）、近门横向制动（0.2）和转弯协调（0.45）。

## 检查点和评测口径

每 40 次更新及训练结束时，在固定验证赛道上用覆盖 3–20 m/s 的指令评测 1,800 步。先比较存活率减去速度平均绝对误差与最高指令速度的比值，再比较平均穿门数和最大横向偏差。输出文件包括 `metrics.jsonl`、`config.yaml`、`last.pt`、`best.pt` 及最佳策略的 `pilot.ts`。游戏只需同目录下配套的 `pilot.ts` 和 `config.yaml`。

`--eval` 统计从起飞开始的所有有效帧。`--speed-eval` 默认每档 30 秒，速度统计跳过每档前 10 秒，事故与穿门从第一帧计数。可加 `--straight` 进行直线对照。达标要求全程无碰撞或漏门、至少穿过一门、累计倒飞不足一秒且速度平均绝对误差不超过指令的 10%。

[10 m/s 主线复测](../docs/main-10mps.json)使用种子参数 3826191，每条赛道飞行 180 秒。64 条均达标，平均穿过 154.47 道门，稳定段平均前进速度 9.62 m/s。其他速度表现见[多档评测](../docs/speed-evaluation.md)，高速度下仍有撞门和漏门风险。
