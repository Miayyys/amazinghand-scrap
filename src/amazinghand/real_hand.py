"""真机 AmazingHand（右手，8 个 SCS0009 舵机）的底层控制。

角度约定：对外接口一律用"相对中位"的弧度，和仿真里 finger{k}_motor{j} 关节角的零点、方向一致。
发给舵机的角度 = 中位 + 相对角。

顺序约定：对外的 8 维向量按仿真执行器顺序排列，
即 [finger1_motor1, finger1_motor2, ..., finger4_motor2]，finger1..4 = 食指、中指、无名指、拇指。
真机舵机 ID 的接法不同（正对手掌从右往左：拇指 1/2、食指 3/4、中指 5/6、无名指 7/8），
由 SERVO_IDS 做映射。
"""

from __future__ import annotations

import time

import numpy as np
from rustypot import Scs0009PyController

# 按仿真执行器顺序排列的舵机 ID：食指、中指、无名指、拇指，每根手指 (motor1, motor2)。
SERVO_IDS = [3, 4, 5, 6, 7, 8, 1, 2]

# 各舵机的中位标定（度），按舵机 ID 1..8 排列，来自官方 PythonExample 的 MiddlePos 标定流程。
MIDDLE_POS_DEG_BY_ID = np.array([-3, 6, 2, 0, 0, 0, -4, 8], dtype=float)

# 相对中位的目标范围（弧度），和仿真里 motor 关节的 range 一致。
CMD_LIMIT = np.pi / 2
# 舵机绝对角度的硬限（弧度）。舵机自身限位约 ±144°，留一点余量。
# 插值过程中允许经过 CMD_LIMIT 之外，这样起点在范围外时也能平滑地走回来。
SERVO_ABS_LIMIT = np.deg2rad(140)

# 张开姿态：每根手指 (motor1, motor2) = (-35°, 35°)，和官方 demo 的 OpenHand 一致。
OPEN_POSE = np.deg2rad(np.array([-35.0, 35.0] * 4))


class SafetyStop(RuntimeError):
    """监测到异常，已关闭扭矩。"""


class RealHand:
    def __init__(self, port: str = "/dev/ttyACM0", baudrate: int = 1_000_000, timeout: float = 0.05):
        self.c = Scs0009PyController(serial_port=port, baudrate=baudrate, timeout=timeout)
        self.middle = np.deg2rad(MIDDLE_POS_DEG_BY_ID[np.array(SERVO_IDS) - 1])
        self.torque_on = False

    # ---- 读 ----
    def read_raw_positions(self) -> np.ndarray:
        """舵机绝对角度（弧度）。SCS0009 不支持 sync read，只能逐个读。"""
        return np.array([self.c.read_present_position(i)[0] for i in SERVO_IDS])

    def read_positions(self) -> np.ndarray:
        """相对中位的角度（弧度）。"""
        return self.read_raw_positions() - self.middle

    def read_loads(self) -> np.ndarray:
        return np.array([self.c.read_present_load(i)[0] for i in SERVO_IDS], dtype=float)

    # ---- 写 ----
    def _write_goal(self, q_rel: np.ndarray) -> None:
        raw = np.clip(self.middle + q_rel, -SERVO_ABS_LIMIT, SERVO_ABS_LIMIT)
        self.c.sync_write_goal_position(SERVO_IDS, list(raw))

    def set_torque(self, on: bool) -> None:
        self.c.sync_write_torque_enable(SERVO_IDS, [1 if on else 0] * len(SERVO_IDS))
        self.torque_on = on

    def enable_holding(self) -> np.ndarray:
        """先把目标位置写成当前位置再使能扭矩，避免舵机冲向寄存器里的旧目标。返回当前相对角。"""
        raw = self.read_raw_positions()
        self.c.sync_write_goal_position(SERVO_IDS, list(raw))
        self.set_torque(True)
        return raw - self.middle

    def move_to(
        self,
        target: np.ndarray,
        duration: float,
        rate_hz: float = 50.0,
        max_load: float = 600.0,
        max_track_err: float = np.deg2rad(40),
    ) -> list[dict]:
        """从当前位置线性插值到 target（相对中位，弧度），过程中监测负载和跟踪误差。返回日志。

        target 限制在 CMD_LIMIT 内；起点用当前读数，可以在 CMD_LIMIT 外。
        """
        target = np.clip(np.asarray(target, dtype=float), -CMD_LIMIT, CMD_LIMIT)
        start = self.read_positions()
        n = max(1, int(duration * rate_hz))
        log = []
        t0 = time.perf_counter()
        for k in range(1, n + 1):
            cmd = start + (target - start) * k / n
            self._write_goal(cmd)
            q = self.read_positions()
            load = self.read_loads()
            log.append({"t": time.perf_counter() - t0, "cmd": cmd, "q": q, "load": load})
            err = np.abs(q - cmd)
            if np.abs(load).max() > max_load or err.max() > max_track_err:
                self.set_torque(False)
                raise SafetyStop(
                    f"步 {k}/{n}: 负载 {np.round(load)}，跟踪误差(°) {np.round(np.rad2deg(err), 1)}"
                )
            sleep = t0 + k / rate_hz - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
        return log

    def close(self) -> None:
        if self.torque_on:
            self.set_torque(False)

    def __enter__(self) -> RealHand:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
