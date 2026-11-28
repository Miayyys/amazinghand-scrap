# AmazingHand 右手模型

来源：[pollen-robotics/AmazingHand](https://github.com/pollen-robotics/AmazingHand) 的 `Demo/AHSimulation/AHSimulation/AH_Right/mjcf/`，提交 `3e8241074df3436a3044ced4881e3bb2133aa725`（2026-04-03）。上游用 [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot) 从 Onshape CAD 导出（见 `config.json`）。

许可证：代码 Apache 2.0（见 `LICENSE`），机械设计 CC BY 4.0。

导入时只做了两处删减：没有复制 onshape-to-robot 的 `.part` 元数据文件，也没有复制 `robot.xml` 没引用的网格。之后对模型的所有修改都在 git 历史里，跟上游对比用 `git log -- models/amazinghand`。

## 结构

- 每根手指由两个 SCS0009 舵机通过球铰连杆驱动。闭链用 `robot.xml` 末尾的 `connect` 等式约束闭合。
- 执行器是 `finger{1..4}_motor{1,2}`。两个舵机反向转（motor1 正、motor2 负）是弯曲，同向转是侧摆。
- 指尖位置的 site 是 `tip1` 到 `tip4`。
