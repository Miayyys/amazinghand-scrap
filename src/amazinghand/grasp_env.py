"""递物抓取的 RL 环境（基于 reaf-sim / MuJoCo Playground），导入时注册为 AmazingHandGrasp。

- 场景：models/amazinghand/scene_grasp.xml。手竖着立在桌上，手心朝 +x。
- 每个回合分三段：
  1. 人拿着物体递到手前（holder 的 weld 把物体定住）：一般递到手心前；小物体（最大边长 ≤ 45 mm）
     80% 递到拇指和食指对捏的位置（指尖前），像人递小东西那样。1.0–2.0 秒后用 0.2–0.4 秒逐渐松手
     （weld 越来越软，最后关掉），像人感觉到对方握住了才慢慢放开。一半回合按人递东西的
     习惯摆朝向（最薄的方向朝手心），另一半完全随机；物体真实表面离手心 3–15 mm；
  2. 完全松手后手要自己握住，再过 0.5–1.0 秒；
  3. 模拟拿着东西搬运：手依次经过 3 个搬运位姿（抬高 5–25 cm、前后左右移动、转一定角度），最后
     降到桌面附近（放下，但不松手），一直到 8 秒结束。每段都是起止平稳的 minimum-jerk 轨迹，段间
     随机停顿。每回合的搬运强度决定最大转角（15° → 180°）、最快速度和加速度；强度在 [0, level]
     里取，level 按课程调整（开始搬运的回合里撑到结束的比例高就加，低就减）。
- 物体：grasp_objects.py 的物体库，每个并行世界一个（基本形状和组合形状，8–280 g）。
- 控制和舵机模型与转动任务相同（hand_sim.py），指令延迟按真机实测放宽到 20–70 ms。
- 观测：policy 组是 teacher 用的，含本体感知和物体的特权信息；critic 组再加上阶段、接触力、手本身的
  运动（重力方向、速度）。真机不装 IMU，所以手本身的运动不给策略。
- 奖励：接触（按每段持续贴住的时间）、拇指和其余部位两边夹住、松手后不掉（搬运越猛分越高）、相对滑动、
  掉落、没碰到物体的手指弯曲（小物体用不着的手指就别握）、动作平滑、动作超出 ±1、接近堵转的力矩。
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import mujoco
import numpy as np
import torch
from dm_env import specs
from mujoco_playground._src.rl import env_registry
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import DomainRandomizationResetter
from reaf.simulation.torch import FeatureProducer
from reaf.simulation.torch import action_history
from reaf.simulation.torch import environment
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import noise

from amazinghand import grasp_mdp as mdp
from amazinghand import hand_sim
from amazinghand.finger_space import FLEX_RANGE, to_motors
from amazinghand.grasp_objects import object_library
from amazinghand.hand_sim import CONTROL_DT, SIM_DT

ENV_ID = "AmazingHandGrasp"
SCENE = Path(__file__).resolve().parents[2] / "models" / "amazinghand" / "scene_grasp.xml"
EPISODE_SECS = 8.0
N_WAYPOINTS = 4  # 3 个搬运位姿 + 1 个放下位姿
RELEASE_TC = (0.02, 1.0)  # 松手过程中 holder weld 的时间常数：从场景里的 0.02 s 到几乎没劲的 1 s
SETTLE_TIME = 0.3  # 接触持续这么久才算贴住

# 张开的手型：四指伸直（flex -30°），拇指向前伸（-30°），不侧摆。
HOME_FLEX = np.deg2rad([-30.0, -30.0, -30.0, -30.0])
HOME_ABD = np.zeros(4)
HOME_MOTORS = to_motors(HOME_FLEX, HOME_ABD)
# 拇指和食指对捏的手型（"OK" 手势）：只有食指的远节能碰到拇指的远节，中指最近也差 2 cm。
# 用来定小物体递过来的位置（两个远节碰上的地方）。
PINCH_FLEX = np.deg2rad([60.0, -30.0, -30.0, 30.0])
PINCH_ABD = np.deg2rad([0.0, 0.0, 0.0, 20.0])

# 接触传感器的顺序：每根手指近节、远节，最后是手掌。grasp_mdp 按这个顺序取拇指（finger4）。
CONTACT_GEOMS = tuple(f"col_finger{k}_{seg}" for k in (1, 2, 3, 4) for seg in ("proximal", "distal")) + ("col_palm",)


@dataclasses.dataclass(frozen=True)
class HomeState:
    """张开的手稳定后的状态。

    qpos：完整 qpos（闭链的被动关节要和舵机角一致，所以重置时整段写入，再单独改物体位姿）；
    palm：手心参考点的世界坐标；thumb_top：张开的拇指最高点的高度；
    pinch：对捏手型下拇指和食指远节相碰的点（世界坐标）；
    front_x：手掌和三根手指（不含拇指）前表面的 x 坐标，按 (y, z) 网格排列，没有手的格子是 -1；
    网格从 (FRONT_Y0, FRONT_Z0) 开始，间距 FRONT_STEP。
    """
    qpos: np.ndarray
    palm: np.ndarray
    pinch: np.ndarray
    thumb_top: float
    front_x: np.ndarray


FRONT_Y0, FRONT_Z0, FRONT_STEP = -0.07, 0.04, 0.002
FRONT_NY, FRONT_NZ = 71, 141  # y ∈ [-0.07, 0.07]，z ∈ [0.04, 0.32]


@functools.cache
def home_state() -> HomeState:
    """在 CPU 上让张开的手稳定下来，再从手前方往 -x 打射线，量出手的前表面。"""
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    # 先摆对捏手型，记下拇指和食指远节相碰的点（物体挪到远处放在地上，免得挡住手指）
    data.eq_active[model.equality("holder_weld").id] = 0
    data.qpos[model.joint("object").qposadr[0] + np.arange(3)] = [0.5, 0.5, 0.05]
    data.ctrl[:] = to_motors(PINCH_FLEX, PINCH_ABD)
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    fromto = np.zeros(6)
    mujoco.mj_geomDistance(model, data, model.geom("col_finger4_distal").id, model.geom("col_finger1_distal").id,
                           0.05, fromto)
    pinch = (fromto[:3] + fromto[3:]) / 2
    mujoco.mj_resetData(model, data)
    data.ctrl[:] = HOME_MOTORS
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    thumb_top = max(
        data.geom(n).xpos[2] + model.geom(n).size[0] for n in CONTACT_GEOMS if n.startswith("col_finger4"))

    # 射线只打手掌和食指、中指、无名指：其余 geom 移到第 5 组（拇指由 thumb_top 另外处理）
    hit_group = 3
    targets = {"col_palm"} | {f"col_finger{k}_{s}" for k in (1, 2, 3) for s in ("proximal", "distal")}
    for g in range(model.ngeom):
        if model.geom(g).name not in targets:
            model.geom_group[g] = 5
    mujoco.mj_forward(model, data)
    groups = np.zeros(6, np.uint8)
    groups[hit_group] = 1
    front = np.full((FRONT_NY, FRONT_NZ), -1.0)
    geomid = np.zeros(1, np.int32)
    start_x = 0.3
    for i in range(FRONT_NY):
        for j in range(FRONT_NZ):
            pnt = np.array([start_x, FRONT_Y0 + i * FRONT_STEP, FRONT_Z0 + j * FRONT_STEP])
            dist = mujoco.mj_ray(model, data, pnt, np.array([-1.0, 0, 0]), groups, 1, -1, geomid)
            if dist >= 0:
                front[i, j] = start_x - dist
    return HomeState(data.qpos.copy(), data.site("palm").xpos.copy(), pinch, float(thumb_top), front)


# ---------------- 设备 ----------------

class ObjectShapeDevice(sim_device.MultiAssetDevice):
    """MultiAssetDevice 再加两个测量：当前物体的包围盒半边长和质量（给 teacher 当特权信息）。"""

    def __init__(self, *, name: str = "", body_name: str, n_objects: int = 128):
        lib = object_library(n_objects)
        super().__init__(name=name, body_name=body_name, assets=lib.assets)
        self._lib = lib
        self._extents: torch.Tensor = None  # pyrefly: ignore[bad-assignment]
        self._masses: torch.Tensor = None  # pyrefly: ignore[bad-assignment]
        self._points: torch.Tensor = None  # pyrefly: ignore[bad-assignment]
        self._axis_sizes: torch.Tensor = None  # pyrefly: ignore[bad-assignment]
        self._grip: dict[str, torch.Tensor] = {}

    def initialize(self, simulator) -> None:
        super().initialize(simulator)
        dev = simulator.data.qpos.device
        self._extents = torch.as_tensor(self._lib.half_extents, dtype=torch.float32, device=dev)
        self._masses = torch.as_tensor(self._lib.masses, dtype=torch.float32, device=dev)[:, None]
        self._points = torch.as_tensor(self._lib.surface_points, dtype=torch.float32, device=dev)
        self._axis_sizes = self._points.amax(1) - self._points.amin(1)
        self._grip = {k: torch.as_tensor(getattr(self._lib, f"grip_{k}"), dtype=torch.float32, device=dev)
                      for k in ("center", "away", "size")}

    @property
    def asset_index(self) -> torch.Tensor:
        return self._asset_index  # pyrefly: ignore[bad-return]

    @property
    def half_extents(self) -> torch.Tensor:
        return self._extents[self.asset_index]

    @property
    def surface_points(self) -> torch.Tensor:
        """(nworld, N_POINTS, 3) 各世界当前物体在物体系里的表面点。"""
        return self._points[self.asset_index]

    @property
    def axis_sizes(self) -> torch.Tensor:
        """(nworld, 3) 物体沿自身三个坐标轴的实际长度。"""
        return self._axis_sizes[self.asset_index]

    def grip(self, key: str) -> torch.Tensor:
        """各世界当前物体的握持部位：center (n, 3)、away (n, 3)、size (n,)，见 grasp_objects。"""
        return self._grip[key][self.asset_index]

    def substep_measurements_spec(self):
        return {**super().substep_measurements_spec(),
                f"{self.name}/half_extents": specs.Array(shape=(3,), dtype=np.float32),
                f"{self.name}/mass": specs.Array(shape=(1,), dtype=np.float32)}

    def get_measurements(self, simulator):
        return {**super().get_measurements(simulator),
                f"{self.name}/half_extents": self.half_extents,
                f"{self.name}/mass": self._masses[self.asset_index]}


def _quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], -1)


def _rotvec_to_quat(v: torch.Tensor) -> torch.Tensor:
    angle = torch.linalg.norm(v, dim=-1, keepdim=True)
    axis = v / angle.clamp(min=1e-9)
    return torch.cat([torch.cos(angle / 2), axis * torch.sin(angle / 2)], -1)


def _slerp(q0: torch.Tensor, q1: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """四元数球面插值，u 形状 (n, 1)。"""
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = dot.abs().clamp(max=1.0)
    theta = torch.acos(dot)
    sin = torch.sin(theta)
    small = sin < 1e-4
    w0 = torch.where(small, 1 - u, torch.sin((1 - u) * theta) / sin.clamp(min=1e-4))
    w1 = torch.where(small, u, torch.sin(u * theta) / sin.clamp(min=1e-4))
    q = w0 * q0 + w1 * q1
    return q / torch.linalg.norm(q, dim=-1, keepdim=True)


def _min_jerk(u: torch.Tensor) -> torch.Tensor:
    """minimum-jerk 进度曲线：起止速度、加速度都是 0。"""
    return u**3 * (10 - 15 * u + 6 * u**2)


class HandoverDevice(sim_device.Device):
    """递物和搬运。每个物理子步按各世界的时间：
    - 人等手抓稳了才松手：拇指和另一根手指（食指、中指、无名指任一节）都以至少 grip_force 牛压着物体，
      而且所有舵机关节都慢于 grip_speed rad/s（手指不再合拢），连续 stable_time 秒就算抓稳；再过 react
      秒（人的反应时间）开始松手。一直没抓稳的话到 t_release 的初值（超时）也松手。
    - t < t_release 时启用 holder 的 weld（人还拿着物体）；之后 release_dur 秒内 weld 的时间常数
      从 RELEASE_TC[0] 按指数涨到 RELEASE_TC[1]（越来越软，相当于人慢慢松手），然后关掉；
    - 松手结束后再过 hold_time 秒开始搬运（t_carry），松手时间提前时 t_carry 跟着提前；
    - t ≥ t_carry 后手（carrier，手通过 weld 跟着动）沿航点轨迹走：第 k 段从 seg_start[k] 开始，
      用时 seg_dur[k]，手心参考点从 wp_pos[k] 走到 wp_pos[k+1]，姿态从 wp_quat[k] 转到 wp_quat[k+1]。
      位姿都以手心参考点为准，转动也绕手心。
    参数由 GraspResetter 在每个回合开始时写入。

    时间用本回合自己的时钟（仿真时间减去 t_offset）：rsl-rl 开训时会把各世界的回合时间随机拨到
    0–8 秒之间（让重置错开），仿真时间会突然往前跳。直接用仿真时间的话，手座会从原位一下被拽到
    搬运轨迹中间，物理会炸。检测到往前跳就把跳过的部分记进 t_offset，轨迹照样从头开始。
    """

    def __init__(self, *, name: str = "", n_waypoints: int = N_WAYPOINTS, contact_sensor: str = "contacts",
                 grip_force: float = 0.2, grip_speed: float = 0.5, stable_time: float = 0.2):
        self._name = name
        self._k = n_waypoints
        self._data = None
        self._contact_sensor = contact_sensor
        self._grip = dict(force=grip_force, speed=grip_speed, stable_time=stable_time)

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, simulator) -> None:
        mj, data = simulator.mj_model, simulator.data
        self._data = data
        self._carrier = int(mj.body_mocapid[mj.body("carrier").id])
        self._holder = int(mj.body_mocapid[mj.body("holder").id])
        self._eq = mj.equality("holder_weld").id
        self._model = simulator.model
        dev, n, k = data.qpos.device, data.qpos.shape[0], self._k
        self.home_pos = torch.as_tensor(mj.body("carrier").pos, dtype=torch.float32, device=dev)
        self.home_quat = torch.as_tensor(mj.body("carrier").quat, dtype=torch.float32, device=dev)
        # 手心参考点在手的坐标系里的位置；carrier 位置 = 手心位置 - R·palm_offset
        self.palm_offset = hand_sim.quat_rotate_inv(
            self.home_quat, torch.as_tensor(mj.site("palm").pos, dtype=torch.float32, device=dev))
        self.home_palm = self.home_pos + hand_sim.quat_rotate(self.home_quat, self.palm_offset)
        self.t_release = torch.full((n,), 1e9, device=dev)
        self.release_dur = torch.full((n,), 0.3, device=dev)
        self.t_carry = torch.full((n,), 1e9, device=dev)
        self.wp_pos = self.home_palm.expand(n, k + 1, 3).clone()
        self.wp_quat = self.home_quat.expand(n, k + 1, 4).clone()
        self.seg_start = torch.full((n, k), 1e9, device=dev)
        self.seg_dur = torch.ones((n, k), device=dev)
        self.hold_pos = torch.zeros((n, 3), device=dev)
        self.level = torch.zeros((n, 1), device=dev)  # 课程等级，只用来记录
        self.severity = torch.zeros((n, 1), device=dev)  # 本回合搬运强度 0–1，越猛"握住"的分越高
        self.max_angle = torch.zeros((n,), device=dev)  # 本回合各位姿相对竖直的最大转角（弧度），评估用
        self.pinch = torch.zeros((n,), device=dev)  # 本回合物体递到对捏位置（1）还是手心前（0），评估用
        self.last_t = torch.zeros((n,), device=dev)  # 最近一个子步的仿真时间；重置时据此判断上个回合有没有撑满
        self.t_offset = torch.zeros((n,), device=dev)
        self.react = torch.zeros((n,), device=dev)
        self.stable = torch.zeros((n,), device=dev)  # 已经连续抓稳了多少秒
        self.grasped = torch.zeros((n,), device=dev)  # 本回合是因为抓稳才松手（1）还是超时（0），评估用
        self._dt = float(mj.opt.timestep)
        # 接触传感器每段 4 维：found、合力 xyz（见 grasp_env 里 contacts 设备的 fields）
        adr = [int(mj.sensor(f"{self._contact_sensor}/{g}").adr[0]) for g in CONTACT_GEOMS]
        self._force_idx = torch.tensor([a + 1 + i for a in adr for i in range(3)], device=dev)
        self._thumb_seg = torch.tensor([i for i, g in enumerate(CONTACT_GEOMS) if g.startswith("col_finger4")],
                                       device=dev)
        self._finger_seg = torch.tensor(
            [i for i, g in enumerate(CONTACT_GEOMS) if g.startswith(("col_finger1", "col_finger2", "col_finger3"))],
            device=dev)
        self._motor_dof = torch.tensor(
            [int(mj.joint(f"finger{k}_motor{j}").dofadr[0]) for k in (1, 2, 3, 4) for j in (1, 2)], device=dev)
        self._phase = torch.zeros((n, 1), device=dev)
        self._ar = torch.arange(n, device=dev)

    def reset(self, simulator, env_mask=None) -> None:
        del simulator, env_mask

    def set_episode(self, env_mask: torch.Tensor, **values: torch.Tensor) -> None:
        for k, v in values.items():
            getattr(self, k)[env_mask] = v[env_mask].to(getattr(self, k).dtype)

    def set_holder(self, env_mask: torch.Tensor, pos: torch.Tensor, quat: torch.Tensor) -> None:
        d = self._data
        d.mocap_pos[:, self._holder] = torch.where(env_mask[:, None], pos.to(d.mocap_pos.dtype),
                                                   d.mocap_pos[:, self._holder])
        d.mocap_quat[:, self._holder] = torch.where(env_mask[:, None], quat.to(d.mocap_quat.dtype),
                                                    d.mocap_quat[:, self._holder])

    def _apply(self, data) -> None:
        sim_t = data.time.to(self.t_release.dtype)
        jump = sim_t - self.last_t
        self.t_offset = torch.where(jump < -1e-6, 0.0, self.t_offset)  # 时间倒退：世界重置了
        self.t_offset = self.t_offset + torch.where(jump > 0.01, jump, 0.0)  # 往前跳：回合时间被随机拨过
        self.last_t.copy_(sim_t)  # 要拷贝：data.time 是 float32 时 .to() 返回的就是它本身，重置时会被清零
        t = sim_t - self.t_offset
        self._check_grip(data, t)
        u_rel = ((t - self.t_release) / self.release_dur).clamp(0.0, 1.0)
        tc = RELEASE_TC[0] * (RELEASE_TC[1] / RELEASE_TC[0]) ** u_rel
        self._model.eq_solref[:, self._eq, 0] = tc.to(self._model.eq_solref.dtype)
        data.eq_active[:, self._eq] = t < self.t_release + self.release_dur
        tau = t - self.t_carry
        seg = ((tau[:, None] >= self.seg_start).sum(1) - 1).clamp(0, self._k - 1)
        u = ((tau - self.seg_start[self._ar, seg]) / self.seg_dur[self._ar, seg]).clamp(0.0, 1.0)
        u = _min_jerk(u)[:, None]
        p0, p1 = self.wp_pos[self._ar, seg], self.wp_pos[self._ar, seg + 1]
        q0, q1 = self.wp_quat[self._ar, seg], self.wp_quat[self._ar, seg + 1]
        palm = p0 + (p1 - p0) * u
        quat = _slerp(q0, q1, u)
        pos = palm - hand_sim.quat_rotate(quat, self.palm_offset.expand_as(palm))
        data.mocap_pos[:, self._carrier] = pos.to(data.mocap_pos.dtype)
        data.mocap_quat[:, self._carrier] = quat.to(data.mocap_quat.dtype)
        self._phase = ((t >= self.t_release).float() + (tau >= 0).float())[:, None]

    def _check_grip(self, data, t: torch.Tensor) -> None:
        """人还拿着物体时看手抓稳了没有，抓稳了就把松手时间提前到 react 秒后。"""
        g = self._grip
        n = t.shape[0]
        force = torch.linalg.norm(data.sensordata[:, self._force_idx].view(n, -1, 3), dim=-1)
        thumb = force[:, self._thumb_seg].amax(1) >= g["force"]
        finger = force[:, self._finger_seg].amax(1) >= g["force"]
        still = data.qvel[:, self._motor_dof].abs().amax(1) < g["speed"]
        holding = t < self.t_release
        self.stable = (self.stable + self._dt) * (thumb & finger & still & holding)
        trig = (self.stable >= g["stable_time"]) & (t + self.react < self.t_release)
        shift = torch.where(trig, t + self.react - self.t_release, 0.0)
        self.t_release += shift
        self.t_carry += shift
        self.grasped = torch.where(trig, 1.0, self.grasped)

    def on_substep(self, simulator) -> None:
        self._apply(simulator.data)

    def on_begin_stepping(self, simulator, env_mask=None) -> None:
        self._apply(simulator.data)

    def substep_measurements_spec(self):
        return {f"{self._name}/phase": specs.Array(shape=(1,), dtype=np.float32),
                f"{self._name}/hold_pos": specs.Array(shape=(3,), dtype=np.float32),
                f"{self._name}/level": specs.Array(shape=(1,), dtype=np.float32),
                f"{self._name}/severity": specs.Array(shape=(1,), dtype=np.float32)}

    def get_measurements(self, simulator):
        return {f"{self._name}/phase": self._phase, f"{self._name}/hold_pos": self.hold_pos,
                f"{self._name}/level": self.level, f"{self._name}/severity": self.severity}


class ContactTimer(FeatureProducer):
    """每段手指（和手掌）已经连续接触物体多少秒，一离开就清零。"""

    def __init__(self, name: str = "contact_timer", *, n_segments: int, nworld: int = 1,
                 xpu_device: str = "cuda:0"):
        self._name = name
        self._t = torch.zeros((nworld, n_segments), device=xpu_device)

    @property
    def name(self) -> str:
        return self._name

    def required_features_keys(self) -> set[str]:
        return {"contacts/found"}

    def produced_features_spec(self):
        return {"contact_time": specs.Array(shape=self._t.shape[1:], dtype=np.float32)}

    def on_step(self, required_features) -> None:
        found = required_features["contacts/found"].reshape(self._t.shape) > 0
        self._t = (self._t + CONTROL_DT) * found

    def on_begin_stepping(self, required_features, env_mask=None) -> None:
        self.reset(env_mask)

    def reset(self, env_mask=None) -> None:
        if env_mask is None:
            self._t.zero_()
        else:
            self._t[env_mask] = 0.0

    def produce_features(self, required_features):
        return {"contact_time": self._t}


# ---------------- 重置 ----------------

def _random_quat(n: int, device) -> torch.Tensor:
    q = torch.randn(n, 4, device=device)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    return q * torch.sign(q[:, :1] + 1e-9)


def _mat_to_quat(m: torch.Tensor) -> torch.Tensor:
    """旋转矩阵转单位四元数（wxyz），按最大分量分支，数值稳定。"""
    m00, m11, m22 = m[:, 0, 0], m[:, 1, 1], m[:, 2, 2]
    cands = torch.stack([
        torch.stack([1 + m00 + m11 + m22, m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]], -1),
        torch.stack([m[:, 2, 1] - m[:, 1, 2], 1 + m00 - m11 - m22, m[:, 0, 1] + m[:, 1, 0], m[:, 0, 2] + m[:, 2, 0]], -1),
        torch.stack([m[:, 0, 2] - m[:, 2, 0], m[:, 0, 1] + m[:, 1, 0], 1 - m00 + m11 - m22, m[:, 1, 2] + m[:, 2, 1]], -1),
        torch.stack([m[:, 1, 0] - m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 1, 2] + m[:, 2, 1], 1 - m00 - m11 + m22], -1),
    ], 1)  # (n, 4, 4)：第 k 行在第 k 个分量最大时最准
    k = torch.stack([m00 + m11 + m22, m00, m11, m22], -1).argmax(-1)
    q = cands[torch.arange(m.shape[0], device=m.device), k]
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    return q * torch.where(q[:, :1] < 0, -1.0, 1.0)


def _handover_quat(axis_sizes: torch.Tensor, max_perturb: float) -> torch.Tensor:
    """人递东西的朝向：物体最薄的方向朝手心（世界 x），最长的方向随机朝横向（y）或竖直（z），
    各轴正反随机，再加不超过 max_perturb 弧度的随机小转动。"""
    n, dev = axis_sizes.shape[0], axis_sizes.device
    order = axis_sizes.argsort(-1)  # 薄、中、长
    long_to_z = torch.rand(n, device=dev) < 0.5
    target = torch.stack([torch.zeros(n, dtype=torch.long, device=dev),
                          torch.where(long_to_z, 1, 2), torch.where(long_to_z, 2, 1)], -1)
    sign = torch.where(torch.rand(n, 3, device=dev) < 0.5, -1.0, 1.0)
    rot = torch.zeros(n, 3, 3, device=dev)
    idx = torch.arange(n, device=dev)[:, None].expand(-1, 3)
    rot[idx, target, order] = sign  # 世界轴 target[j] = 物体轴 order[j]
    rot[:, 0] *= torch.linalg.det(rot)[:, None]  # 保证是右手系（行列式 +1），翻转薄的方向不影响
    v = torch.randn(n, 3, device=dev)
    v = v / torch.linalg.norm(v, dim=-1, keepdim=True) * max_perturb * torch.rand(n, 1, device=dev)
    return _quat_mul(_rotvec_to_quat(v), _mat_to_quat(rot))


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(3, device=q.device)
    return torch.stack([hand_sim.quat_rotate(q, eye[i].expand(q.shape[0], 3)) for i in range(3)], -1)


class GraspResetter(environment.EnvironmentReset):
    """手回到张开姿态；物体出现在手心前方，不碰到手；抽取本回合松手的超时、人的反应时间和搬运轨迹。

    搬运课程：每回合的强度 severity 在 [0, level] 里均匀取，(lo, hi) 形式的参数按 lo + (hi-lo)·severity
    取上限：最大转角、最快线速度/加速度、最快角速度/角加速度。每结束 update_every 个开始了搬运的回合，
    统计其中撑到回合结束的比例，高于 promote 就把 level 加 step，低于 demote 就减 step。
    搬运前就掉了的回合不算：那是没握住，和搬运强度无关（小物体、螺丝刀这些难握的物体多了以后，
    按全部回合算的话比例永远到不了 promote，课程会一直停在 0）。
    level 设成固定值并把 adaptive 设为 False 就不再调整（评估时用）。
    """

    def __init__(
        self,
        gap: tuple[float, float] = (0.003, 0.015),
        lateral: float = 0.02,
        height: tuple[float, float] = (-0.015, 0.035),
        pinch_max_size: float = 0.045,  # 握持部位不超过这么粗才可能递到对捏点
        p_pinch: float = 0.8,
        pinch_jitter: float = 0.01,
        p_handover_pose: float = 0.9,
        max_perturb: float = np.deg2rad(20.0),
        release_timeout: tuple[float, float] = (2.5, 3.0),
        react_time: tuple[float, float] = (0.1, 0.3),
        release_time: tuple[float, float] = (0.2, 0.4),
        hold_time: tuple[float, float] = (0.5, 1.0),
        carry_box: tuple[tuple[float, float], ...] = ((-0.15, 0.15), (-0.2, 0.2), (0.05, 0.25)),
        place_box: tuple[tuple[float, float], ...] = ((-0.15, 0.15), (-0.2, 0.2), (0.0, 0.03)),
        angle: tuple[float, float] = (np.deg2rad(15.0), np.pi),
        place_tilt: float = np.deg2rad(15.0),
        lin_vel: tuple[float, float] = (0.3, 1.2),
        lin_acc: tuple[float, float] = (1.5, 15.0),
        ang_vel: tuple[float, float] = (1.0, 5.0),
        ang_acc: tuple[float, float] = (4.0, 40.0),
        pause: tuple[float, float] = (0.0, 0.4),
        init_level: float = 0.1,
        promote: float = 0.5,
        demote: float = 0.25,
        step: float = 0.05,
        update_every: int = 2000,
        episode_secs: float = EPISODE_SECS,
    ):
        self._p = dict(gap=gap, lateral=lateral, height=height, pinch_max_size=pinch_max_size, p_pinch=p_pinch,
                       pinch_jitter=pinch_jitter, p_handover_pose=p_handover_pose,
                       max_perturb=max_perturb, release_timeout=release_timeout, react_time=react_time,
                       release_time=release_time,
                       hold_time=hold_time,
                       carry_box=carry_box, place_box=place_box, angle=angle, place_tilt=place_tilt,
                       lin_vel=lin_vel, lin_acc=lin_acc, ang_vel=ang_vel, ang_acc=ang_acc, pause=pause)
        self.level, self.adaptive = init_level, True
        self._cur = dict(promote=promote, demote=demote, step=step, update_every=update_every,
                         episode_secs=episode_secs)
        self._ended = self._survived = None
        self._calls = 0

    def on_startup(self) -> None:
        home = home_state()
        dev = self._env.xpu_device
        self._qpos0 = torch.as_tensor(home.qpos, dtype=torch.float32, device=dev)
        self._palm = torch.as_tensor(home.palm, dtype=torch.float32, device=dev)
        self._pinch = torch.as_tensor(home.pinch, dtype=torch.float32, device=dev)
        self._thumb_top = home.thumb_top
        self._front = torch.as_tensor(home.front_x, dtype=torch.float32, device=dev)
        self._ended = torch.zeros((), device=dev)
        self._survived = torch.zeros((), device=dev)

    def _update_curriculum(self, handover: HandoverDevice, env_mask: torch.Tensor) -> None:
        c = self._cur
        # 启动时的第一次重置不算；这时 handover 里还是上个回合的参数
        ended = env_mask & (handover.last_t > 0) & (handover.last_t - handover.t_offset >= handover.t_carry)
        self._ended += ended.sum()
        self._survived += (ended & (handover.last_t >= c["episode_secs"] - 0.01)).sum()
        self._calls += 1
        if not self.adaptive or self._calls % 50:  # 每 50 次重置才同步一次 GPU
            return
        n = self._ended.item()
        if n < c["update_every"]:
            return
        rate = self._survived.item() / n
        if rate > c["promote"]:
            self.level = min(1.0, self.level + c["step"])
        elif rate < c["demote"]:
            self.level = max(0.0, self.level - c["step"])
        self._ended.zero_()
        self._survived.zero_()

    def on_reset(self, config, env_mask: torch.Tensor) -> None:
        del config
        p, dev = self._p, self._env.xpu_device
        n = self._env.nworld
        layer = self._env.device_layer
        data = layer.sim.data
        data.qpos[env_mask] = self._qpos0.to(data.qpos.dtype)
        data.qvel[env_mask] = 0.0
        hand = layer.get_device("hand")
        hand.set_ctrl(env_mask, hand.home_ctrl)

        def u(lo, hi, *shape):
            return lo + (hi - lo) * torch.rand(n, *shape, device=dev)

        # 朝向：一部分按人递东西的习惯，其余完全随机。
        shape = layer.get_device("object_shape")
        quat = torch.where((torch.rand(n, 1, device=dev) < p["p_handover_pose"]),
                           _handover_quat(shape.axis_sizes, p["max_perturb"]), _random_quat(n, dev))
        # 有指定握持部位的物体（螺丝刀的握把）：人递的是握持部位，物体其余部分（杆）不朝下
        # （朝下会顶到拇指，摆放时就只能整个抬高，握把对不准）。
        away = shape.grip("away")
        flip = torch.einsum("nij,nj->ni", _quat_to_mat(quat), away)[:, 2] < -0.5
        quat = torch.where(flip[:, None], _quat_mul(torch.tensor([0.0, 1.0, 0.0, 0.0], device=dev).expand(n, 4), quat),
                           quat)
        # 位置按表面点算：横向和高度让握持部位的中心（没有指定握持部位时是物体实际范围的中心）对准目标，
        # 最低点高过张开的拇指；再沿 x 推到每个表面点都在手的前表面（手掌是斜的）和手心参考点前方至少 gap 处。
        # 握持部位够细的物体：握持部位中心对准对捏点（各方向 ±pinch_jitter），但同样不能贴进手里。
        R = _quat_to_mat(quat)
        pts = torch.einsum("nij,npj->npi", R, shape.surface_points)
        lo, hi = pts.amin(1), pts.amax(1)
        has_grip = (away != 0).any(-1, keepdim=True)
        off = torch.where(has_grip, torch.einsum("nij,nj->ni", R, shape.grip("center")), (lo + hi) / 2)
        pinch = (shape.grip("size") <= p["pinch_max_size"]) & (torch.rand(n, device=dev) < p["p_pinch"])
        jit = p["pinch_jitter"]
        cy = torch.where(pinch, self._pinch[1] + u(-jit, jit), self._palm[1] + u(-p["lateral"], p["lateral"]))
        cz = torch.where(pinch, self._pinch[2] + u(-jit, jit), self._palm[2] + u(*p["height"]))
        y = cy - off[:, 1]
        z = torch.maximum(cz - off[:, 2], self._thumb_top + 0.005 - lo[:, 2])
        iy = ((pts[..., 1] + y[:, None] - FRONT_Y0) / FRONT_STEP).round().long()
        iz = ((pts[..., 2] + z[:, None] - FRONT_Z0) / FRONT_STEP).round().long()
        inside = (iy >= 0) & (iy < FRONT_NY) & (iz >= 0) & (iz < FRONT_NZ)
        front = torch.where(inside, self._front[iy.clamp(0, FRONT_NY - 1), iz.clamp(0, FRONT_NZ - 1)], -1.0)
        front = torch.maximum(front, self._palm[0])
        x = (front - pts[..., 0]).amax(1) + u(*p["gap"])
        x = torch.where(pinch, torch.maximum(x, self._pinch[0] + u(-jit, jit) - off[:, 0]), x)
        pos = torch.stack([x, y, z], -1)
        obj = layer.get_device("object_world")
        obj.set_pos(env_mask, pos)
        obj.set_quat(env_mask, quat)
        obj.set_vel(env_mask, torch.zeros(n, 6, device=dev))
        handover = layer.get_device("handover")
        handover.set_holder(env_mask, pos, quat)
        self._update_curriculum(handover, env_mask)

        # 搬运轨迹：强度 severity∈[0, level]。
        t_rel = u(*p["release_timeout"])
        rel_dur = u(*p["release_time"])
        sev = u(0.0, self.level, 1)

        def scale(lo_hi):
            return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * sev[:, 0]

        k = N_WAYPOINTS
        boxes = [p["carry_box"]] * (k - 1) + [p["place_box"]]
        offs = torch.stack([torch.stack([u(*b[i]) for i in range(3)], -1) for b in boxes], 1)  # (n, k, 3)
        # 搬运位姿：绕随机轴转 [0, 最大转角]；放下位姿：基本竖直（小倾斜）加绕竖直轴转
        axis = torch.randn(n, k, 3, device=dev)
        axis = axis / torch.linalg.norm(axis, dim=-1, keepdim=True)
        ang = torch.rand(n, k, device=dev) * scale(p["angle"])[:, None]
        ang[:, -1] = torch.rand(n, device=dev) * p["place_tilt"]
        rot = _rotvec_to_quat(axis * ang[..., None])
        yaw = (torch.rand(n, device=dev) * 2 - 1) * scale(p["angle"]).clamp(max=np.pi / 2)
        yaw_q = _rotvec_to_quat(torch.stack([torch.zeros_like(yaw), torch.zeros_like(yaw), yaw], -1))
        rot[:, -1] = _quat_mul(yaw_q, rot[:, -1])
        home_palm, home_quat = handover.home_palm, handover.home_quat
        wp_pos = torch.cat([home_palm.expand(n, 1, 3), home_palm + offs], 1)
        wp_quat = torch.cat([home_quat.expand(n, 1, 4), _quat_mul(rot, home_quat.expand(n, k, 4))], 1)
        # 每段用时：minimum-jerk 的峰值速度 1.875·d/T、峰值加速度 5.77·d/T²，按强度对应的上限反推
        d = torch.linalg.norm(wp_pos[:, 1:] - wp_pos[:, :-1], dim=-1)
        dot = (wp_quat[:, 1:] * wp_quat[:, :-1]).sum(-1).abs().clamp(max=1.0)
        theta = 2 * torch.acos(dot)
        lim = {key: scale(p[key])[:, None] for key in ("lin_vel", "lin_acc", "ang_vel", "ang_acc")}
        dur = torch.stack([
            1.875 * d / lim["lin_vel"], torch.sqrt(5.77 * d / lim["lin_acc"]),
            1.875 * theta / lim["ang_vel"], torch.sqrt(5.77 * theta / lim["ang_acc"]),
            torch.full_like(d, 0.3),
        ], 0).amax(0)
        gaps = torch.cat([torch.zeros(n, 1, device=dev), u(*p["pause"], k - 1)], 1)
        seg_start = torch.cumsum(gaps + torch.cat([torch.zeros(n, 1, device=dev), dur[:, :-1]], 1), 1)
        max_angle = 2 * torch.acos((_quat_mul(rot, home_quat.expand(n, k, 4)) * home_quat).sum(-1).abs()
                                   .clamp(max=1.0)).amax(1)
        handover.set_episode(
            env_mask,
            t_release=t_rel,
            react=u(*p["react_time"]),
            stable=torch.zeros(n, device=dev),
            grasped=torch.zeros(n, device=dev),
            release_dur=rel_dur,
            t_carry=t_rel + rel_dur + u(*p["hold_time"]),
            wp_pos=wp_pos,
            wp_quat=wp_quat,
            seg_start=seg_start,
            seg_dur=dur,
            hold_pos=pos - self._palm,  # 重置时手的姿态和世界系一致
            level=torch.full((n, 1), self.level, device=dev),
            severity=sev,
            max_angle=max_angle,
            pinch=pinch.float(),
        )


# ---------------- 环境配置 ----------------

TORSION = 0.002  # 防转摩擦系数（米）：硬塑料对硬塑料几乎是点接触，给得小


def _scene_spec() -> mujoco.MjSpec:
    """场景加上接触设置：手的碰撞体用 condim 4（滑动摩擦 + 绕法向的防转摩擦，系数在域随机化里设）。

    condim 3 只有滑动摩擦，两指捏住的物体能绕两指连线自由转出去，捏得越紧越容易被挤掉。
    """
    spec = mujoco.MjSpec.from_file(str(SCENE))
    for g in spec.geoms:
        if g.name.startswith("col_") or g.name == "object":
            g.condim = 4
    return spec


def grasp_env(n_objects: int = 128) -> config.Environment:
    proprio = hand_sim.proprio_obs()
    privileged = {
        "joint_vel": config.Obs("hand_state/joint_vel").configure(output_shape=(8,)),
        "object_pos": config.Obs("object/xpos").configure(output_shape=(3,)),
        "object_rot": config.Obs(mdp.obs_object_rot6).configure(output_shape=(6,)),
        "object_linvel": config.Obs(mdp.obs_object_linvel).configure(output_shape=(3,)),
        "object_angvel": config.Obs(mdp.obs_object_angvel).configure(output_shape=(3,)),
        "object_hold_offset": config.Obs(mdp.obs_object_hold_offset).configure(output_shape=(3,)),
        "object_extents": config.Obs("object_shape/half_extents").configure(output_shape=(3,)),
        "object_mass": config.Obs("object_shape/mass").configure(output_shape=(1,)),
        "contacts": config.Obs(mdp.obs_contacts).configure(output_shape=(len(CONTACT_GEOMS),)),
        "contact_time": config.Obs(mdp.obs_contact_time, settle_time=SETTLE_TIME).configure(
            output_shape=(len(CONTACT_GEOMS),)),
    }
    critic_only = {
        "phase": config.Obs(mdp.obs_phase).configure(output_shape=(3,)),
        "base_vel": config.Obs(mdp.obs_base_vel).configure(output_shape=(6,)),
        "contact_force": config.Obs(mdp.obs_contact_force).configure(output_shape=(3 * len(CONTACT_GEOMS),)),
        # 手本身的运动（手的坐标系）只给 critic：真机不装 IMU，策略不能依赖它，只能从物体相对手的
        # 运动和接触里察觉搬运时的晃动。
        "gravity": config.Obs(mdp.obs_gravity).configure(output_shape=(3,)),
        "base_angvel": config.Obs(mdp.obs_base_angvel).configure(output_shape=(3,)),
        "base_linvel": config.Obs(mdp.obs_base_linvel).configure(output_shape=(3,)),
    }

    max_offset = 0.08
    rewards = {
        "contact": config.Reward(mdp.reward_contact, settle_time=SETTLE_TIME, weight=0.5),
        "opposition": config.Reward(mdp.reward_opposition, settle_time=SETTLE_TIME, weight=0.5),
        "hold": config.Reward(mdp.reward_hold, carry_bonus=2.0, weight=1.0),
        "slip": config.Reward(mdp.reward_slip, weight=0.5),
        "idle_fingers": config.Reward(mdp.reward_idle_fingers, home_flex=float(HOME_FLEX[0]),
                                      max_flex=float(FLEX_RANGE[1]), weight=0.25),
        "dropped": config.Reward(mdp.reward_dropped, max_offset=max_offset, weight=50.0),
        "action_rate": config.Reward(hand_sim.reward_action_rate, weight=0.01),
        "action_overshoot": config.Reward(hand_sim.reward_action_overshoot, weight=1.0),
        # 力矩在 60% 上限以内不罚：握东西要持续用力，只罚接近堵转
        "torque": config.Reward(hand_sim.reward_torque, free_fraction=0.6, weight=0.5),
    }
    metrics = {
        "phase_reached": config.Metric(mdp.metric_phase, reduce="max"),
        "thumb_contact": config.Metric(mdp.metric_thumb_contact, reduce="mean"),
        "finger_contacts": config.Metric(mdp.metric_finger_contacts, reduce="mean"),
        "segments_in_contact": config.Metric(mdp.metric_segments_in_contact, reduce="mean"),
        "opposition": config.Metric(mdp.metric_opposition, reduce="mean"),
        "idle_bend": config.Metric(mdp.reward_idle_fingers, home_flex=float(HOME_FLEX[0]),
                                   max_flex=float(FLEX_RANGE[1]), reduce="mean"),
        "carry_level": config.Metric(mdp.metric_carry_level, reduce="mean"),
        "carry_severity": config.Metric(mdp.metric_carry_severity, reduce="mean"),
    }

    task_layer = config.TaskLayer(
        command_feature_producers={
            "action_history": config.Component(
                action_history.ActionHistory, key="actions", history_length=2, feature_shape=(8,)),
        },
        command_processors={"finger_delta": hand_sim.finger_actions(HOME_FLEX, HOME_ABD)},
        feature_producers={
            "contact_timer": config.Component(ContactTimer, n_segments=len(CONTACT_GEOMS)),
        },
        rewards=rewards,
        metrics=metrics,
        terminations={"dropped": config.Term(hand_sim.terminate_if, condition=mdp.dropped, max_offset=max_offset)},
    )

    devices = {
        **hand_sim.hand_devices(HOME_MOTORS),
        "object_shape": config.Component(ObjectShapeDevice, body_name="object", n_objects=n_objects),
        "object": config.Component(
            sim_device.FreeDevice, body_name="object", joint_name="object",
            measurements=["xpos", "xquat", "joint_vel"], reference_site_name="palm"),
        "object_world": config.Component(
            sim_device.FreeDevice, body_name="object", joint_name="object", measurements=["xpos", "xquat"]),
        "base": config.Component(
            sim_device.FreeDevice, body_name="hand_mount", joint_name="hand_mount",
            measurements=["xpos", "xquat", "joint_vel"]),
        "handover": config.Component(HandoverDevice),
        # netforce：每段的所有接触合成一个力（世界系），用来判断拇指和其余部位是不是从两边夹住
        "contacts": config.Component(sim_device.ContactSensorDevice, fields=("found", "force")).configure_spec(
            objtype="geom", objname=CONTACT_GEOMS, reftype="body", refname="object", reduce="netforce"),
    }

    # 指令延迟：真机开环回放实测比仿真多 20–30 ms，放宽到 20–70 ms。
    device_layer = config.DeviceLayer(devices=devices, **hand_sim.hand_device_processors(delay=(0.020, 0.070)))

    resetters = {
        "grasp": config.Component(GraspResetter),
        "domain_randomization": config.Component(
            DomainRandomizationResetter,
            terms={
                # 真机手指是打印件（硬塑料）。MuJoCo 取两个 geom 里较大的摩擦系数，所以实际是
                # max(手, 物体)：塑料物体 0.3–0.5，玩偶这类布面更高。
                "object_friction": config.Term(
                    model_randomization.randomize_field, field="geom_friction", pattern=r"object_shape/\d+",
                    noise={0: noise.uniform(0.3, 0.8, op="replace"), 1: noise.uniform(TORSION, TORSION, op="replace")}),
                "hand_friction": config.Term(
                    model_randomization.randomize_field, field="geom_friction", pattern=r"col_.*",
                    noise={0: noise.uniform(0.3, 0.45, op="replace"), 1: noise.uniform(TORSION, TORSION, op="replace")}),
                **hand_sim.actuator_randomization(),
            },
        ),
    }

    return config.Environment(
        base_scene=_scene_spec(),
        device_layer=device_layer,
        task_layer=task_layer,
        observation_adapter={
            "policy": config.ObsGroup(terms={**proprio, **privileged}, enable_noise=True),
            "critic": config.ObsGroup(terms={**proprio, **privileged, **critic_only}, enable_noise=False),
        },
        resetters=resetters,
        nan_termination=True,
        episode_length_secs=EPISODE_SECS,
        sim=config.Sim(control_timestep=CONTROL_DT, simulation_timestep=SIM_DT, nconmax=64, njmax=500),
    )


env_registry.register(ENV_ID, hand_sim.HandRunnerCfg(), env_cfg_fn=grasp_env)
