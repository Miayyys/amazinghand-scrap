# AmazingHand 右手模型

来源：[pollen-robotics/AmazingHand](https://github.com/pollen-robotics/AmazingHand) 的 `Demo/AHSimulation/AHSimulation/AH_Right/mjcf/`，提交 `3e8241074df3436a3044ced4881e3bb2133aa725`（2026-04-03）。上游用 [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot) 从 Onshape CAD 导出（见 `config.json`）。

许可证：代码 Apache 2.0（见 `LICENSE`），机械设计 CC BY 4.0。

导入时只做了两处删减：没有复制 onshape-to-robot 的 `.part` 元数据文件，也没有复制 `robot.xml` 没引用的网格。之后对模型的所有修改都在 git 历史里，跟上游对比用 `git log -- models/amazinghand`。

## 结构

- 每根手指由两个 SCS0009 舵机通过球铰连杆驱动。闭链用 `robot.xml` 末尾的 `connect` 等式约束闭合。
- 执行器是 `finger{1..4}_motor{1,2}`。两个舵机反向转（motor1 正、motor2 负）是弯曲，同向转是侧摆。
- 指尖位置的 site 是 `tip1` 到 `tip4`。

## 相对上游的修改

- 碰撞体：上游只有视觉网格（`contype=0`）。手掌加了一个盒子 `col_palm`，每根手指的近节、远节各加一个胶囊体 `col_finger{k}_{proximal,distal}`。它们都由 MuJoCo 按对应外壳网格的包围盒自动拟合（编译器开了 `fitaabb`），不改变质量和惯量。
- 手指 1–3 的近节和手掌之间排除了接触：`col_palm` 的包围盒覆盖了近节根部的装配位置。

## 场景

- `scene.xml`：上游的场景，手竖直放置，带 mink IK 用的指尖目标点。
- `scene_palm_up.xml`：手内转动用的场景。用 `attach` 把整只手挂到绕 y 轴转了 -90° 的安装座上，手心朝上、手指朝 -x；手掌上放一个 30 g 的圆柱（半径 20 mm、长 80 mm），轴沿 y 方向。
