# AmazingHand 递物抓取

用 [AmazingHand](https://github.com/pollen-robotics/AmazingHand)（8 个舵机的低成本灵巧手）接住人递过来的各种物体，拿起底座甩动也不掉。
策略只用一个 USB 摄像头和舵机角度，在 MuJoCo Warp 里用强化学习训练，零样本迁移到真机。

## 效果

**仿真**：12 个场景同时跑完整回合：人递物体、手抓稳后人松手、整只手被抬起来甩动。

![仿真抓取](docs/media/sim_grasp.gif)

[高清视频](docs/media/sim_grasp.mp4)。物体有方块、圆柱、球、胶囊、椭球、手柄、哑铃、L 形块和螺丝刀，大小 28–196 mm。

**真机**：student 策略只看摄像头画面和舵机角。

| 玩偶（2 倍速） | 蓝色证件 |
|---|---|
| ![真机抓玩偶](docs/media/real_plush.gif) | ![真机抓证件](docs/media/real_card.gif) |
| [视频](docs/media/real_plush.mp4) | [视频](docs/media/real_card.mp4) |

展示视频是从多次运行中挑出的效果较好的片段。仿真里优先挑握法像人的场景：拇指一直压着，另有至少两根手指握住，甩动时物体在手里基本不动。

## 方法

- **仿真**：`scene_grasp.xml`。手竖着立在桌上，物体由"人手"（mocap 上的 weld）递到手心前或拇指与食指之间。
  人等手抓稳了才松手，然后整只手被随机甩动。物体库有 9 类，随机大小和质量。螺丝刀递过来时让手抓握把。
- **执行器**：舵机参数用真机激励数据辨识，仿真和真机的关节曲线误差约 1.1°。训练时随机化指令延迟、摩擦和执行器参数。
- **Teacher**：用 PPO（rsl-rl）训练，能看到物体位姿、大小、质量和接触。
- **Student**：输入是两通道分割图（手、物体），以手为中心裁成 64×64，加上舵机角和历史动作；网络是 CNN + GRU，用 DAgger 模仿 teacher。
- **真机**：摄像头画面按颜色分割出手和物体，用的是和仿真相同的裁剪；50 Hz 闭环控制。

细节和进展记录见 [`docs/roadmap.md`](docs/roadmap.md)，模型的修改见 [`models/amazinghand/README.md`](models/amazinghand/README.md)。

## 复现

环境：Linux，NVIDIA 显卡（在 RTX 4060 Laptop 8 GB 上开发），[uv](https://docs.astral.sh/uv/)。

```bash
uv sync
```

**1. 训练 teacher**：2000 次迭代，在 RTX 4060 Laptop 上约 4 小时。

```bash
uv run python scripts/train.py --logdir runs/grasp_teacher --overrides '{"max_iterations": 2000}'
uv run python scripts/summarize_run.py runs/grasp_teacher       # 训练曲线摘要
```

**2. 蒸馏 student**：1500 次迭代，约 2.6 小时。

```bash
uv run python scripts/train_student.py runs/grasp_teacher --logdir runs/student
```

**3. 仿真评估和可视化**

```bash
uv run python scripts/eval_grasp.py runs/grasp_teacher --level 1                  # 按物体种类、大小、甩动强度统计掉落率
uv run python scripts/eval_grasp.py runs/student --student --level 1 [--image no_object]
uv run python scripts/watch_grasp.py runs/grasp_teacher                            # MuJoCo 窗口里实时看
uv run python scripts/show_handover.py --ckpt runs/grasp_teacher --per_kind 32 --pick best --n 12 \
    --size 320 --elevation -28 --out data/sim_demo.mp4                                 # 上面的仿真视频
```

**4. 真机**：右手，8 个 SCS0009 舵机，串口 `/dev/ttyACM0`；USB 摄像头 `/dev/video2`，放在手的正前方，手后面放一块深灰色背景板。

```bash
uv run python scripts/real_grasp.py preview                          # 调分割阈值和 ROI，s 保存
uv run python scripts/real_grasp.py run runs/student --seconds 8 --hold_max 30
uv run python scripts/real_grasp.py grip pinch2                      # 不用策略，测固定手型
```

舵机中位标定在 `src/amazinghand/real_hand.py`。现在的分割按颜色识别物体，要用绿、青、蓝、紫这类鲜艳颜色的物体。

**（可选）重新辨识舵机参数**：结果要手动写回 `models/amazinghand/robot.xml`。

```bash
uv run python scripts/collect_sysid.py       # 真机上跑激励轨迹
uv run python scripts/identify_servo.py      # 拟合参数
```

## 目录

| 路径 | 内容 |
|---|---|
| `models/amazinghand/` | MuJoCo 模型（上游导入后加了碰撞体、手掌外壳、底座，以及辨识出的舵机参数）、抓取场景 |
| `src/amazinghand/grasp_env.py`、`grasp_mdp.py`、`grasp_objects.py` | 递物抓取环境、奖励和观测、物体库 |
| `src/amazinghand/hand_sim.py`、`finger_space.py` | 动作处理、舵机延迟和域随机化；弯曲/侧摆与舵机角的换算 |
| `src/amazinghand/student.py` | 分割图渲染和裁剪、student 网络 |
| `src/amazinghand/real_hand.py`、`real_camera.py` | 真机舵机控制、摄像头和分割 |
| `src/amazinghand/sysid.py`、`excitation.py` | 舵机参数辨识 |
| `scripts/` | 训练、评估、可视化、真机运行 |

## 许可证

`models/amazinghand/` 来自 [pollen-robotics/AmazingHand](https://github.com/pollen-robotics/AmazingHand)：代码 Apache 2.0，机械设计 CC BY 4.0。
