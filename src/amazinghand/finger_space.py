"""手指的"弯曲/侧摆"坐标和舵机角之间的换算。

每根手指两个舵机：反向转是弯曲，同向转是侧摆。
    motor1 = flex + abd
    motor2 = -flex + abd
flex 正方向是往手心弯，abd 正方向在食指、中指、无名指上是往拇指侧，在拇指上是往食指侧。
8 维舵机向量按仿真执行器顺序排列：[f1m1, f1m2, f2m1, f2m2, f3m1, f3m2, f4m1, f4m2]。
"""

import numpy as np

# 8 个舵机关节（也是执行器）的名字，按仿真执行器顺序。
MOTOR_JOINTS = [f"finger{f}_motor{m}" for f in range(1, 5) for m in (1, 2)]

# 安全工作范围（弧度），参照官方 demo 用过的姿态：张开 flex=-35°，握拳 flex=90°。
FLEX_RANGE = np.deg2rad([-35.0, 90.0])
ABD_RANGE = np.deg2rad([-20.0, 20.0])


def to_motors(flex: np.ndarray, abd: np.ndarray) -> np.ndarray:
    """flex, abd 形状 (..., 4) -> 舵机角 (..., 8)。"""
    flex = np.asarray(flex, dtype=float)
    abd = np.asarray(abd, dtype=float)
    m = np.empty(flex.shape[:-1] + (8,))
    m[..., 0::2] = flex + abd
    m[..., 1::2] = -flex + abd
    return m


def from_motors(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """舵机角 (..., 8) -> (flex, abd)，各 (..., 4)。"""
    m = np.asarray(m, dtype=float)
    return (m[..., 0::2] - m[..., 1::2]) / 2, (m[..., 0::2] + m[..., 1::2]) / 2
