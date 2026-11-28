"""系统辨识用的激励轨迹。

所有轨迹都在 flex/abd 坐标下设计，再换算成 8 维舵机指令（仿真执行器顺序，相对中位，弧度）。
四根手指同时运动；侧摆时所有手指同向。拇指的侧摆幅度减半，弯曲范围按比例压缩到
[FLEX_OPEN, THUMB_FLEX_MAX]：食指弯曲超过约 40° 时，拇指弯曲超过 20° 就会碰到食指，
辨识数据里不要有接触力。用缩放而不是截断，保持阶跃、正弦的信号形状。
"""

import numpy as np

from amazinghand.finger_space import ABD_RANGE, FLEX_RANGE, to_motors

FLEX_OPEN = FLEX_RANGE[0]
FLEX_MID = np.deg2rad(25.0)
THUMB_ABD_SCALE = 0.5
THUMB_FLEX_MAX = np.deg2rad(10.0)


def _segments(rate_hz: float, seed: int) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """返回 [(名字, flex(T,4), abd(T,4)), ...]。"""
    rng = np.random.default_rng(seed)
    dt = 1.0 / rate_hz
    segs = []

    def hold(flex_val, abd_val, dur):
        n = int(dur * rate_hz)
        return np.full((n, 4), flex_val), np.full((n, 4), abd_val)

    # 1) 弯曲阶跃：不同幅度，往返，每个台阶停 1.2 s，看延迟、上升、稳态误差。
    levels = np.deg2rad([0, 30, -10, 60, 20, 85, 45, -35, 10, -35])
    f = np.concatenate([hold(v, 0.0, 1.2)[0] for v in levels])
    segs.append(("flex_steps", f, np.zeros_like(f)))

    # 2) 弯曲正弦扫频：0.3 -> 4 Hz，幅度 25°，绕 FLEX_MID。
    dur = 16.0
    t = np.arange(0, dur, dt)
    f0, f1 = 0.3, 4.0
    phase = 2 * np.pi * (f0 * t + (f1 - f0) / (2 * dur) * t**2)
    f = FLEX_MID + np.deg2rad(25.0) * np.sin(phase)
    segs.append(("flex_chirp", np.repeat(f[:, None], 4, 1), np.zeros((len(t), 4))))

    # 3) 侧摆阶跃和正弦，弯曲保持在 FLEX_MID。
    levels = np.deg2rad([0, 15, -15, 8, -8, 0])
    a = np.concatenate([hold(0.0, v, 1.0)[1] for v in levels])
    t = np.arange(0, 6.0, dt)
    a = np.concatenate([a, np.repeat((np.deg2rad(15.0) * np.sin(2 * np.pi * 1.0 * t))[:, None], 4, 1)])
    segs.append(("abd", np.full_like(a, FLEX_MID), a))

    # 4) 随机多正弦：每根手指相位独立，flex、abd 同时激励。
    t = np.arange(0, 20.0, dt)
    freqs = np.array([0.2, 0.5, 0.9, 1.6, 2.5])
    flex = np.full((len(t), 4), FLEX_MID)
    abd = np.zeros((len(t), 4))
    for k in range(4):
        ph = rng.uniform(0, 2 * np.pi, (2, len(freqs)))
        flex[:, k] += np.deg2rad(30.0) / len(freqs) * 2 * np.sin(2 * np.pi * freqs * t[:, None] + ph[0]).sum(1)
        abd[:, k] += np.deg2rad(12.0) / len(freqs) * 2 * np.sin(2 * np.pi * freqs * t[:, None] + ph[1]).sum(1)
    segs.append(("multisine", flex, abd))
    return segs


def build(rate_hz: float = 50.0, seed: int = 0) -> tuple[np.ndarray, list[tuple[str, int, int]]]:
    """返回 (cmds(T,8), [(段名, 起始步, 结束步), ...])。指令已限制在安全范围内。"""
    cmds, index, n = [], [], 0
    for name, flex, abd in _segments(rate_hz, seed):
        flex = np.clip(flex, *FLEX_RANGE)
        abd = np.clip(abd, *ABD_RANGE)
        abd[:, 3] *= THUMB_ABD_SCALE
        scale = (THUMB_FLEX_MAX - FLEX_OPEN) / (FLEX_RANGE[1] - FLEX_OPEN)
        flex[:, 3] = FLEX_OPEN + (flex[:, 3] - FLEX_OPEN) * scale
        cmds.append(to_motors(flex, abd))
        index.append((name, n, n + len(flex)))
        n += len(flex)
    return np.concatenate(cmds), index
