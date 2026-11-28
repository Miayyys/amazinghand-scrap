# AmazingHand 右手模型

来源：[pollen-robotics/AmazingHand](https://github.com/pollen-robotics/AmazingHand) 的 `Demo/AHSimulation/AHSimulation/AH_Right/mjcf/`，提交 `3e8241074df3436a3044ced4881e3bb2133aa725`（2026-04-03）。上游用 [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot) 从 Onshape CAD 导出（见 `config.json`）。

许可证：代码 Apache 2.0（见 `LICENSE`），机械设计 CC BY 4.0。

导入时只做了两处删减：没有复制 onshape-to-robot 的 `.part` 元数据文件，也没有复制 `robot.xml` 没引用的网格。之后对模型的所有修改都在 git 历史里，跟上游对比用 `git log -- models/amazinghand`。

## 结构

- 每根手指由两个 SCS0009 舵机通过球铰连杆驱动。闭链用 `robot.xml` 末尾的 `connect` 等式约束闭合。
- 执行器是 `finger{1..4}_motor{1,2}`。两个舵机反向转（motor1 正、motor2 负）是弯曲，同向转是侧摆。
- 指尖位置的 site 是 `tip1` 到 `tip4`。

## 相对上游的修改

- 碰撞体：上游只有视觉网格（`contype=0`）。每根手指的近节、远节各加一个胶囊体 `col_finger{k}_{proximal,distal}`，由 MuJoCo 按对应外壳网格的包围盒自动拟合（编译器开了 `fitaabb`），不改变质量和惯量。
- 手掌、手背外壳：上游 MJCF 没有，真机上装着。网格来自上游 `cad/stl/Amazing Hand Parts - R-Palm_Shell.stl` / `R-Top_Shell.stl`（`assets/r_palm_shell.stl`、`r_top_shell.stl`），和手掌板在同一坐标系（毫米，`scale=0.001`），所以直接用手掌板的位姿。手掌碰撞体 `col_palm` 是手掌外壳的凸包（`maxhullvert=64`）；手背外壳只做视觉。手掌外壳从手腕到手指是个斜坡（凸出约 36 mm 降到约 7 mm），手心朝上时物体会滚向手指。
- 底座：官方 `cad/stl/Amazing Hand base.stl`（`assets/hand_base.stl`），直径 146 mm 的圆盘座，和手掌板同一坐标系；视觉 + 凸包碰撞 `col_base`。手的坐标系里底座底面在 z = -99 mm。
- 手指 1–3 的近节和手掌之间排除了接触：`col_palm` 覆盖了近节根部的装配位置。

## 场景

- `scene.xml`：上游的场景，手竖直放置，带 mink IK 用的指尖目标点。
- `scene_upright.xml`：和真机目前一样，底座立在桌面上、手指朝上；物体是药瓶尺寸的圆柱（直径 51 mm、长 65 mm、20 g）。静态搜索时这个药瓶在竖立的手里几乎握不住（93 种起始姿态里只有 1 种），拇指在侧面，四指和拇指形不成托。
- `scene_palm_up.xml`：手内转动用的场景，和真机摆放一致：官方底座侧放在桌面上，手腕轴线水平、离桌面 73 mm，手心朝上、手指朝 -x（用 `attach` 把整只手挂到绕 y 轴转了 -90° 的安装座上）。物体是空的塑料药瓶：直径 51 mm、高 65 mm，质量按 20 g 估（没称过），`shellinertia` 薄壁惯量。四指弯 20–30° 时药瓶会立在手心、靠着手指，倾斜约 20°；真机上也能停住（2026-11-28 确认）。
- 舵机和连杆参数（2026-11-28 用真机激励数据辨识，`scripts/identify_servo.py`）：
  - 新增默认类 `scs0009`，8 个舵机关节和执行器都用它。模型是 `τ = clip(kp·e − kv·q̇, ±forcerange) − damping·q̇ − 摩擦`：
    kp=2.06、kv=0.0473、forcerange=±0.0974 N·m、damping=0.00926、armature=2.81e-4、frictionloss=0.0174。
    forcerange/damping ≈ 10.5 rad/s，与 SCS0009 规格的空载速度 10.47 rad/s 吻合；力矩约为规格堵转扭矩的 43%。
  - 被动连杆关节（`mjcf` 类）：armature=0、frictionloss=0.0379。上游是 0.005 / 0.1，让手指的等效惯量大了约两个数量级。
  - 指令到舵机还有约 **20 ms 延迟**，不在 MJCF 里，仿真和 RL 环境要自己加。
  - 拟合误差：训练 1.2°，验证（多正弦段，没参与拟合）1.1°。没建模的部分：真机个别舵机有 1–2° 的稳态误差（死区加连杆预紧）。
