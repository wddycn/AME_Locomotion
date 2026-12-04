# XLL 四足机器人训练

在项目根目录执行以下命令，运行前激活安装了 Isaac Sim、Isaac Lab、本项目扩展及仓库内 `rsl_rl` 的 Python 环境。安装说明见 [README.md](README.md)。

## 任务与阶段

| 阶段 | 训练任务 | 播放任务 | 地形 |
| --- | --- | --- | --- |
| 0 | `AME-XLL-Stage0-v0` | `AME-XLL-Stage0-Play-v0` | 楼梯、方块、粗糙地面、正反坡面 |
| 1 | `AME-XLL-Rough-v0` | `AME-XLL-Rough-Play-v0` | 踏石、沟壑、粗糙平地 |
| 2 | `AME-XLL-Stage2-v0` | `AME-XLL-Stage2-Play-v0` | 综合障碍与粗糙平地 |
| 3 | `AME-XLL-Stage3-v0` | `AME-XLL-Stage3-Play-v0` | 轮胎场、梅花桩、独木桥、栏杆、沟壑、阶梯桥、粗糙平地 |

当前 Stage3 为原联合训练任务。旧的单独梅花桩 Stage3 和 Stage4 已取消注册，旧联合任务名称也不再作为启动入口。内部历史配置类保留用于继承和历史配置引用。训练日志与 checkpoint 保留，已有兼容模型可通过新任务名加载。

## 训练与续训

从头训练 Stage0：

```bash
python scripts/rsl_rl/train.py --task AME-XLL-Stage0-v0 \
  --num_envs 1024 --max_iterations 10000 --headless
```

从 Stage0 续训 Rough、从 Rough 续训 Stage2 时，替换任务名和来源运行目录。以 Stage2 策略续训当前 Stage3 为例：

```bash
python scripts/rsl_rl/train.py --task AME-XLL-Stage3-v0 \
  --resume --load_run '<stage2_run>' --checkpoint '<model.pt>' \
  --run_name stage3_mixed --num_envs 256 --max_iterations 5000 --headless
```

`--load_run` 是 `logs/rsl_rl/xll_ame/` 下实际存在的运行目录名，不能填任务名；`--checkpoint` 是该目录内的模型文件名。请替换占位符。`--max_iterations` 是本次额外训练的迭代数。继续 Stage3 时，将来源换为已有 Stage3 运行目录和 checkpoint。

## 播放与导出

```bash
python scripts/rsl_rl/play.py --task AME-XLL-Stage3-Play-v0 \
  --checkpoint 'logs/rsl_rl/xll_ame/<stage3_run>/model_<iteration>.pt' \
  --real-time --export both
```

Stage3 默认播放 210 个机器人：10 个等级，每种地形每级 3 个，分别位于独立地形块。省略 `--num_envs` 使用全部环境；可显式减少数量，但可能看不到全部地形和等级。关闭播放扰动和课程升降级，保留各地形的速度指令规则。

不加 `--export` 时不导出。`--export both` 输出 `exported/policy.pt` 和 `exported/policy.onnx`，目录位于所加载 checkpoint 的运行目录内。只导出时加 `--export-only`。部署前核对关节顺序、高程图、归一化和动作参数。

Stage0、Rough、Stage2 使用表中对应播放任务名。Stage2 可用 `--num_envs 23` 查看全部列。

## Stage0 与 Rough

Stage0 包括正反楼梯、随机方块、随机粗糙地面、正反坡面，各占 1/6。标准速度随机采样范围为 x −1～1.5 m/s、y −0.5～0.5 m/s、yaw −1～1 rad/s；没有横移、转向专项采样或专项抬脚奖励。

Rough 包含踏石 40%、沟壑 40%、粗糙平地 20%。障碍环境保留前进与目标朝向控制；仅粗糙平地随机跟踪 x −1～1.5 m/s、y −1～1 m/s、yaw −1～1 rad/s，关闭该类环境的目标朝向覆盖。粗糙平地保持初始难度，不用最终位移评价横移、转向练习。

## Stage2

保留原有 20 列障碍，再增加 3 列 `random_rough`，共 23 列：

| 地形 | 列数 |
| --- | ---: |
| 正向楼梯 | 2 |
| 反向楼梯 | 2 |
| stakes1 | 2 |
| stakes2 | 4 |
| stakes3 | 4 |
| hf_gaps | 2 |
| stonebridge | 2 |
| rails | 2 |
| random_rough | 3 |

仅粗糙平地采样 x −1～1.5 m/s、y −1～1 m/s、yaw −1～1 rad/s。原障碍的奖励、指令和课程保留。Stage2 专用配置隔离后续任务继承，Stage3 的地形由自己的配置定义。

## Stage3 当前地形配置

地形块为 8×8 m，10 个等级、25 列，初始等级 0～1，回合 20 秒。

| 地形 | 列数 | 比例 | 主要参数 |
| --- | ---: | ---: | --- |
| 轮胎场 | 5 | 20% | 同块尺寸一致、规则方格排列、外圆相切 |
| 梅花桩 | 5 | 20% | 坑深 1.2→0.15 m，保留桩顶高度扰动 |
| 独木桥 | 3 | 12% | 中央 2×2 m 平台，四向桥宽随机 350～420 mm，坑深 1.2→0.08 m |
| rails | 3 | 12% | 两圈同心方形栏杆，两圈同高且厚度均为 0.1 m，高度 0.05→0.32 m |
| hf_gaps | 3 | 12% | Stage2 同款同心沟壑，坑深 1.2→0.3 m，沟宽 0.2～0.6 m |
| 阶梯桥 | 3 | 12% | 宽 780～820 mm，上三级、顶部平台、下三级 |
| random_rough | 3 | 12% | 用于三方向速度跟踪和基础步态保留 |

轮胎课程共 10 级：外径 500→600 mm、内径 360→300 mm、高度 90→190 mm；单侧环面宽度 70→150 mm。每块内尺寸一致，同等级尺寸相同，重置不重新采样，中央保留出生空地。

阶梯桥每级高度随机 100～140 mm，踏面深度随机 300～340 mm；每块采样一组尺寸，四条路线共用。顶部平台长 0.5 m，高度为 300～420 mm。桥类保留 0.25 m 平坦地形边缘，边缘不是阻挡墙。

速度指令：轮胎前进 0.3～0.7 m/s；梅花桩、桥、栏杆和沟壑前进 0～1.5 m/s，使用目标朝向控制。粗糙平地直接随机跟踪 x −1～1.5 m/s、y −1～1 m/s、yaw −1～1 rad/s。播放时一般障碍固定前进 0.6 m/s，轮胎和粗糙平地保留各自采样规则。

轮胎奖励地面支撑、惩罚踩橡胶表面；行进超过 2 m、至少观察 20 个有效支撑时间步且踩踏比例达到要求才升级，比例门槛由 15% 逐级收紧至 5%。踩踏统计排除出生空地。梅花桩、独木桥和阶梯桥启用坑底触地惩罚；栏杆、沟壑及粗糙平地不启用该专项惩罚。其他障碍沿用位移课程，粗糙平地保持初始难度。

注意：坑底奖励原阈值为脚部低于 −0.1 m，最浅 0.08 m 桥坑可能不触发；当前未增加按地形块边界终止，跨入相邻地形可能影响统计。几何、分流离线检查不代替完整物理仿真验证。

## 独立轮胎阵任务

`AME-XLL-Tire-Array-v0` / `AME-XLL-Tire-Array-Play-v0` 仍独立存在，与 Stage3 大面积轮胎场不同。使用 2×4 个轮胎：外径 500～600 mm、内径 300～360 mm、平放高度 145～185 mm；前进指令 0.4～0.8 m/s，保留固定通道、出口成功及连续三次成功/失败升降级规则。

## 观察训练曲线

```bash
tensorboard --logdir logs/rsl_rl/xll_ame --port 6006
```

只看某次训练时，将 `--logdir` 指向对应运行目录。Stage3 在 `Curriculum/terrain_levels/` 下分别记录 tires、stakes、bridge、rails、gaps、stair_bridge、rough 的等级与即时速度误差，以及轮胎距离、升级率、接触比例等。即时速度误差不能替代整回合评估。

## 配置位置

- [任务注册](source/ame_locomotion/ame_locomotion/tasks/manager_based/ame_locomotion/xll/__init__.py)
- [基础阶段配置](source/ame_locomotion/ame_locomotion/tasks/manager_based/ame_locomotion/xll/velocity_env_cfg_xll.py)
- [Stage2 粗糙平地配置](source/ame_locomotion/ame_locomotion/tasks/manager_based/ame_locomotion/xll/stage2_gait_env_cfg.py)
- [Stage3 联合任务配置](source/ame_locomotion/ame_locomotion/tasks/manager_based/ame_locomotion/xll/stakes_tire_env_cfg.py)
- [轮胎场几何](source/ame_locomotion/ame_locomotion/tasks/manager_based/ame_locomotion/terrains/tire_field_cfg.py)

## Stage3 粗糙平地急停练习

仅 Stage3 的 `random_rough` 指令片段中，以 20% 概率安排急停：先执行随机运动 2～4 秒，然后将 x、y、yaw 同时突变为零，保持 2～3 秒，再采样下一段运动。选中的片段保证存在至少一定平移指令，避免从静止开始。回合重置会清除旧急停定时器。该比例指粗糙平地指令片段的概率，不是全部环境或全部时间的 20%。

Stage0、Rough、Stage2 和 Stage3 其他障碍指令不变，不增加新的奖励或强制冻结关节，继续由策略执行零速度跟踪与平衡。Stage3 播放也包含这些急停片段，便于观察。训练需重启并续训才能学习，旧 checkpoint 本身不会自动获得制动能力。


# 消融实验
机器人资产：
| 项目 | AME XLL 四阶段 | XLL_Lab Rough HIMLoco |
|---|---|---|
| 名义机身复位高度 | `0.36 m` | `0.35 m` |
| PD 增益 | `Kp=20`、`Kd=0.1`，固定 | 名义 `Kp=20`、`Kd=1.0`，每次复位分别乘 `0.8～1.2` |
| 电机惯量与关节摩擦 | `armature=0.0042`，关节摩擦为 `0` | 逐关节 PACE 参数，名义 `armature=0.01521～0.02459`，另有库仑与黏性摩擦，每次复位按各关节名义值的 `80%～120%` 采样 |
| 编码器偏置 | 无 | 电机 PD 使用逐关节偏置，复位时再叠加 `±0.01 rad` |
| 训练时电机指令延迟 | `0～1` 个物理步，即 `0～5 ms` | `2～3` 个物理步，即 `10～15 ms`。训练环境把资产默认的固定 `1` 步力矩延迟改为指令延迟 |

 训练与域随机化：
| 项目 | AME XLL 四阶段 | XLL_Lab Rough HIMLoco |
|---|---|---|
| 接触材质，启动时 | 静、动摩擦各 `0.6～1.2`，恢复系数 `0～0.05` | 静、动摩擦各 `0.2～1.25`，恢复系数 `0` |
| 机身质量和质心，启动时 | 质量加 `−0.5～+1.0 kg`，质心 x/y 各 `±2 cm`、z `±1 cm` | 质量加 `−1～+2 kg`，质心三轴各 `±5 cm` |
| 机身复位 | x/y 各 `±0.5 m`，yaw `±3.14 rad`，水平起步，线速度和角速度均为 `0` | x/y 各 `±1 m`，yaw `±3.14 rad`，roll/pitch 各 `±0.3 rad`，三轴线速度各 `±0.2 m/s`，roll/pitch 角速度各 `±0.05 rad/s` |
| 关节复位 | 名义角乘 `0.95～1.05`，关节初速度 `±0.1 rad/s` | 名义关节角，关节初速度 `0` |
| 水平速度推扰 | 每 `10～15 s`，x/y 速度增量各 `±0.25 m/s` | 每 `16 s`，x/y 速度增量各 `±1.0 m/s` |
| 机身外力 | 无 | 每 8 次周期事件采样一次，各轴 `±30 N`，其余事件清零。事件间隔 `20 ms`，外加力矩为 `0` |

```bash
2026-11-26_11-14-14：原始参数


```