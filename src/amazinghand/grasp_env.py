"""递物抓取的 RL 环境（基于 reaf-sim / MuJoCo Playground），导入时注册为 AmazingHandGrasp。

- 场景：models/amazinghand/scene_grasp.xml。手竖着立在桌上，手心朝 +x。
- 每个回合分三段：
  1. 人拿着物体递到手心前（holder 的 weld 把物体定住），1.0–2.0 秒后松手；
  2. 松手后手要自己握住，再过 0.8–1.2 秒；
  3. 把手抬起 6 cm 并随机甩动（平移和转动的正弦叠加，幅度每回合随机），一直到 6 秒结束。
- 物体：grasp_objects.py 的物体库，每个并行世界一个（基本形状和组合形状，8–280 g）。
- 控制和舵机模型与转动任务相同（hand_sim.py），指令延迟按真机实测放宽到 20–70 ms。
- 观测：policy 组是 teacher 用的，含本体感知和物体的特权信息；critic 组再加上阶段和底座速度。
- 奖励：接触（拇指 + 其余手指包住物体）、松手后不掉（甩动阶段加倍）、相对滑动、掉落、动作平滑、力矩。
"""

from __future__ import annotations

import functools
from pathlib import Path

import mujoco
import numpy as np
import torch
from dm_env import specs
from mujoco_playground._src.rl import env_registry
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import DomainRandomizationResetter
from reaf.simulation.torch import action_history
from reaf.simulation.torch import environment
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import noise

from amazinghand import grasp_mdp as mdp
from amazinghand import hand_sim
from amazinghand.finger_space import to_motors
from amazinghand.grasp_objects import object_library
from amazinghand.hand_sim import CONTROL_DT, SIM_DT

ENV_ID = "AmazingHandGrasp"
SCENE = Path(__file__).resolve().parents[2] / "models" / "amazinghand" / "scene_grasp.xml"
EPISODE_SECS = 6.0

# 张开的手型：四指伸直（flex -30°），拇指向前伸（-30°），不侧摆。
HOME_FLEX = np.deg2rad([-30.0, -30.0, -30.0, -30.0])
HOME_ABD = np.zeros(4)
HOME_MOTORS = to_motors(HOME_FLEX, HOME_ABD)

# 接触传感器的顺序：每根手指近节、远节，最后是手掌。grasp_mdp 按这个顺序取拇指（finger4）。
CONTACT_GEOMS = tuple(f"col_finger{k}_{seg}" for k in (1, 2, 3, 4) for seg in ("proximal", "distal")) + ("col_palm",)


@functools.cache
def home_state() -> tuple[np.ndarray, np.ndarray, float]:
    """在 CPU 上让张开的手稳定下来，返回完整 qpos、手心参考点的世界坐标、拇指最高点的高度。

    闭链的被动关节要和舵机角一致，所以重置时整段写入 qpos，再单独改物体位姿。
    """
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    data.ctrl[:] = HOME_MOTORS
    for _ in range(int(1.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    thumb_top = max(
        data.geom(n).xpos[2] + model.geom(n).size[0] for n in CONTACT_GEOMS if n.startswith("col_finger4"))
    return data.qpos.copy(), data.site("palm").xpos.copy(), float(thumb_top)


# ---------------- 设备 ----------------

class ObjectShapeDevice(sim_device.MultiAssetDevice):
    """MultiAssetDevice 再加两个测量：当前物体的包围盒半边长和质量（给 teacher 当特权信息）。"""

    def __init__(self, *, name: str = "", body_name: str, n_objects: int = 128):
        lib = object_library(n_objects)
        super().__init__(name=name, body_name=body_name, assets=lib.assets)
        self._lib = lib
        self._extents: torch.Tensor = None  # pyrefly: ignore[bad-assignment]
        self._masses: torch.Tensor = None  # pyrefly: ignore[bad-assignment]

    def initialize(self, simulator) -> None:
        super().initialize(simulator)
        dev = simulator.data.qpos.device
        self._extents = torch.as_tensor(self._lib.half_extents, dtype=torch.float32, device=dev)
        self._masses = torch.as_tensor(self._lib.masses, dtype=torch.float32, device=dev)[:, None]

    @property
    def asset_index(self) -> torch.Tensor:
        return self._asset_index  # pyrefly: ignore[bad-return]

    @property
    def half_extents(self) -> torch.Tensor:
        return self._extents[self.asset_index]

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


class HandoverDevice(sim_device.Device):
    """递物和甩动。每个物理子步按各世界的时间：
    - t < t_release 时启用 holder 的 weld（人还拿着物体）；
    - t ≥ t_shake 时把 shaker 抬高 lift，再叠加平移和转动的正弦运动，手通过 weld 跟着动。
    参数由 GraspResetter 在每个回合开始时写入。
    """

    def __init__(self, *, name: str = "", lift: float = 0.06):
        self._name = name
        self._lift = lift
        self._data = None

    @property
    def name(self) -> str:
        return self._name

    def initialize(self, simulator) -> None:
        mj, data = simulator.mj_model, simulator.data
        self._data = data
        self._shaker = int(mj.body_mocapid[mj.body("shaker").id])
        self._holder = int(mj.body_mocapid[mj.body("holder").id])
        self._eq = mj.equality("holder_weld").id
        dev, n = data.qpos.device, data.qpos.shape[0]
        dtype = data.mocap_pos.dtype
        self._home_pos = torch.as_tensor(mj.body("shaker").pos, dtype=dtype, device=dev)
        self._home_quat = torch.as_tensor(mj.body("shaker").quat, dtype=dtype, device=dev)
        self.t_release = torch.full((n,), 1e9, device=dev)
        self.t_shake = torch.full((n,), 1e9, device=dev)
        self.amp = torch.zeros((n, 6), device=dev)
        self.freq = torch.ones((n, 6), device=dev)
        self.phase0 = torch.zeros((n, 6), device=dev)
        self.hold_pos = torch.zeros((n, 3), device=dev)
        self._phase = torch.zeros((n, 1), device=dev)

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
        t = data.time.to(self.t_release.dtype)
        data.eq_active[:, self._eq] = t < self.t_release
        tau = t - self.t_shake
        s = (tau / 0.3).clamp(0.0, 1.0)
        lift = self._lift * s * s * (3 - 2 * s)
        ramp = ((tau - 0.3) / 0.3).clamp(0.0, 1.0)[:, None]
        osc = ramp * self.amp * torch.sin(2 * torch.pi * self.freq * tau[:, None] + self.phase0)
        pos = self._home_pos + osc[:, :3]
        pos[:, 2] += lift
        data.mocap_pos[:, self._shaker] = pos.to(data.mocap_pos.dtype)
        quat = _quat_mul(_rotvec_to_quat(osc[:, 3:]), self._home_quat.expand(t.shape[0], 4))
        data.mocap_quat[:, self._shaker] = quat.to(data.mocap_quat.dtype)
        self._phase = ((t >= self.t_release).float() + (tau >= 0).float())[:, None]

    def on_substep(self, simulator) -> None:
        self._apply(simulator.data)

    def on_begin_stepping(self, simulator, env_mask=None) -> None:
        self._apply(simulator.data)

    def substep_measurements_spec(self):
        return {f"{self._name}/phase": specs.Array(shape=(1,), dtype=np.float32),
                f"{self._name}/hold_pos": specs.Array(shape=(3,), dtype=np.float32)}

    def get_measurements(self, simulator):
        return {f"{self._name}/phase": self._phase, f"{self._name}/hold_pos": self.hold_pos}


# ---------------- 重置 ----------------

def _random_quat(n: int, device) -> torch.Tensor:
    q = torch.randn(n, 4, device=device)
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    return q * torch.sign(q[:, :1] + 1e-9)


def _quat_to_mat(q: torch.Tensor) -> torch.Tensor:
    eye = torch.eye(3, device=q.device)
    return torch.stack([hand_sim.quat_rotate(q, eye[i].expand(q.shape[0], 3)) for i in range(3)], -1)


class GraspResetter(environment.EnvironmentReset):
    """手回到张开姿态；物体以随机姿态出现在手心前方，不碰到手；抽取本回合的松手时间和甩动参数。"""

    def __init__(
        self,
        gap: tuple[float, float] = (0.003, 0.015),
        lateral: float = 0.02,
        height: tuple[float, float] = (-0.015, 0.035),
        t_release: tuple[float, float] = (1.0, 2.0),
        hold_time: tuple[float, float] = (0.8, 1.2),
        max_shift: float = 0.03,
        max_tilt: float = np.deg2rad(25.0),
        freq: tuple[float, float] = (1.5, 4.0),
    ):
        self._p = dict(gap=gap, lateral=lateral, height=height, t_release=t_release, hold_time=hold_time,
                       max_shift=max_shift, max_tilt=max_tilt, freq=freq)

    def on_startup(self) -> None:
        qpos, palm, thumb_top = home_state()
        dev = self._env.xpu_device
        self._qpos0 = torch.as_tensor(qpos, dtype=torch.float32, device=dev)
        self._palm = torch.as_tensor(palm, dtype=torch.float32, device=dev)
        self._thumb_top = thumb_top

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

        # 物体姿态随机；位置让包围盒贴在手心前方 gap 处，并且高过张开的拇指。
        quat = _random_quat(n, dev)
        h = layer.get_device("object_shape").half_extents
        hw = (_quat_to_mat(quat).abs() @ h[:, :, None])[:, :, 0]
        pos = torch.stack([
            self._palm[0] + u(*p["gap"]) + hw[:, 0],
            self._palm[1] + u(-p["lateral"], p["lateral"]),
            torch.maximum(self._palm[2] + u(*p["height"]), self._thumb_top + hw[:, 2] + 0.005),
        ], -1)
        obj = layer.get_device("object_world")
        obj.set_pos(env_mask, pos)
        obj.set_quat(env_mask, quat)
        obj.set_vel(env_mask, torch.zeros(n, 6, device=dev))
        handover = layer.get_device("handover")
        handover.set_holder(env_mask, pos, quat)

        # 甩动：每回合一个强度 severity∈[0,1]，各轴幅度再乘 0.3–1 的随机数。
        t_rel = u(*p["t_release"])
        severity = u(0.0, 1.0, 1)
        amp = severity * u(0.3, 1.0, 6) * torch.tensor([p["max_shift"]] * 3 + [p["max_tilt"]] * 3, device=dev)
        handover.set_episode(
            env_mask,
            t_release=t_rel,
            t_shake=t_rel + u(*p["hold_time"]),
            amp=amp,
            freq=u(*p["freq"], 6),
            phase0=u(0.0, 2 * np.pi, 6),
            hold_pos=pos - self._palm,  # 重置时手的姿态和世界系一致
        )


# ---------------- 环境配置 ----------------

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
    }
    critic_only = {
        "phase": config.Obs(mdp.obs_phase).configure(output_shape=(3,)),
        "base_vel": config.Obs(mdp.obs_base_vel).configure(output_shape=(6,)),
    }

    max_offset = 0.08
    rewards = {
        "contact": config.Reward(mdp.reward_contact, weight=0.5),
        "hold": config.Reward(mdp.reward_hold, shake_scale=2.0, weight=1.0),
        "slip": config.Reward(mdp.reward_slip, weight=0.5),
        "dropped": config.Reward(mdp.reward_dropped, max_offset=max_offset, weight=50.0),
        "action_rate": config.Reward(hand_sim.reward_action_rate, weight=0.01),
        "action_overshoot": config.Reward(hand_sim.reward_action_overshoot, weight=0.1),
        "torque": config.Reward(hand_sim.reward_torque, weight=0.01),
    }
    metrics = {
        "phase_reached": config.Metric(mdp.metric_phase, reduce="max"),
        "thumb_contact": config.Metric(mdp.metric_thumb_contact, reduce="mean"),
        "finger_contacts": config.Metric(mdp.metric_finger_contacts, reduce="mean"),
    }

    task_layer = config.TaskLayer(
        command_feature_producers={
            "action_history": config.Component(
                action_history.ActionHistory, key="actions", history_length=2, feature_shape=(8,)),
        },
        command_processors={"finger_delta": hand_sim.finger_actions(HOME_FLEX, HOME_ABD)},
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
        "contacts": config.Component(sim_device.ContactSensorDevice, fields=("found",)).configure_spec(
            objtype="geom", objname=CONTACT_GEOMS, reftype="body", refname="object"),
    }

    # 指令延迟：真机开环回放实测比仿真多 20–30 ms，放宽到 20–70 ms。
    device_layer = config.DeviceLayer(devices=devices, **hand_sim.hand_device_processors(delay=(0.020, 0.070)))

    resetters = {
        "grasp": config.Component(GraspResetter),
        "domain_randomization": config.Component(
            DomainRandomizationResetter,
            terms={
                "object_friction": config.Term(
                    model_randomization.randomize_field, field="geom_friction", pattern=r"object_shape/\d+",
                    noise={0: noise.uniform(0.4, 1.2, op="replace")}),
                "hand_friction": config.Term(
                    model_randomization.randomize_field, field="geom_friction", pattern=r"col_.*",
                    noise={0: noise.uniform(0.5, 1.2, op="replace")}),
                **hand_sim.actuator_randomization(),
            },
        ),
    }

    return config.Environment(
        base_scene=mujoco.MjSpec.from_file(str(SCENE)),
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
