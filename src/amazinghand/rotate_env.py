"""手内转动药瓶的 RL 环境（基于 reaf-sim / MuJoCo Playground），导入时注册为 AmazingHandRotate。

- 场景：models/amazinghand/scene_palm_up.xml（底座侧放、手心朝上，药瓶立在手心）。
- 控制：50 Hz。动作是 4 根手指 (flex, abd) 的增量，积分后限幅、换算成 8 个舵机目标角，
  再经过 10–40 ms 的随机延迟下发（辨识出的延迟约 20 ms）。
- 观测：policy 组给 teacher 用，包含本体感知（带噪声和偏置）和特权信息（药瓶状态）；critic 组同样内容、不加噪声。
- 奖励：药瓶绕竖直轴的角速度为主，加上掉落、偏移、倾倒、抖动、力矩的惩罚。
"""

from __future__ import annotations

import functools
from pathlib import Path

import mujoco
import numpy as np
import torch
from mujoco_playground._src.rl import env_registry
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import DomainRandomizationResetter
from reaf.simulation.torch import action_history
from reaf.simulation.torch import environment
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import noise

from amazinghand import hand_sim
from amazinghand import rotate_mdp as mdp
from amazinghand.finger_space import to_motors
from amazinghand.hand_sim import CONTROL_DT, SIM_DT

ENV_ID = "AmazingHandRotate"
SCENE = Path(__file__).resolve().parents[2] / "models" / "amazinghand" / "scene_palm_up.xml"

# 初始手型：食指、中指、无名指弯 25°，拇指 -20°，不侧摆。药瓶会立在手心、靠着手指。
HOME_FLEX = np.deg2rad([25.0, 25.0, 25.0, -20.0])
HOME_ABD = np.zeros(4)
HOME_MOTORS = to_motors(HOME_FLEX, HOME_ABD)



# ---------------- 初始状态 ----------------

@functools.cache
def initial_states(n: int = 64, seed: int = 0) -> tuple[np.ndarray, tuple[float, float, float]]:
    """在 CPU 上生成 n 个已经稳定下来的初始状态（完整 qpos），以及药瓶的名义位置。

    闭链的被动关节要和舵机角一致，不能只设 8 个舵机角，所以重置时直接整段写入 qpos。
    做法：手保持在 HOME 姿态，药瓶从手心上方随机位置、随机朝向落下，稳定后记录。
    """
    model = mujoco.MjModel.from_xml_path(str(SCENE))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(seed)
    adr = model.joint("object").qposadr[0]
    vadr = model.joint("object").dofadr[0]
    drop_pos = np.array([-0.075, -0.012, 0.17])
    states, positions = [], []
    while len(states) < n:
        mujoco.mj_resetData(model, data)
        data.ctrl[:] = HOME_MOTORS
        for _ in range(300):  # 先让手到位，药瓶停在远处
            data.qpos[adr:adr + 3] = [0.3, 0.0, 0.4]
            data.qvel[vadr:vadr + 6] = 0.0
            mujoco.mj_step(model, data)
        yaw = rng.uniform(-np.pi, np.pi)
        tilt = rng.normal(0.0, np.deg2rad(5.0), 2)
        quat = np.zeros(4)
        mujoco.mju_euler2Quat(quat, np.array([tilt[0], tilt[1], yaw]), "xyz")
        data.qpos[adr:adr + 3] = drop_pos + np.array([*rng.uniform(-0.006, 0.006, 2), rng.uniform(0.0, 0.01)])
        data.qpos[adr + 3:adr + 7] = quat
        data.qvel[vadr:vadr + 6] = 0.0
        for _ in range(int(1.5 / model.opt.timestep)):
            mujoco.mj_step(model, data)
        if data.qpos[adr + 2] > 0.09 and np.linalg.norm(data.qvel[vadr:vadr + 6]) < 0.05:
            states.append(data.qpos.copy())
            positions.append(data.qpos[adr:adr + 3].copy())
    nominal = tuple(float(x) for x in np.median(np.array(positions), axis=0))
    return np.array(states), nominal


class RotateResetter(environment.EnvironmentReset):
    """每个回合从预先算好的稳定状态里随机挑一个。"""

    def __init__(self, n_states: int = 64):
        self._n_states = n_states
        self._bank: torch.Tensor = None  # pyrefly: ignore[bad-assignment]

    def on_startup(self) -> None:
        states, _ = initial_states(self._n_states)
        self._bank = torch.as_tensor(states, dtype=torch.float32, device=self._env.xpu_device)

    def on_reset(self, config, env_mask: torch.Tensor) -> None:
        del config
        nworld = self._env.nworld
        idx = torch.randint(len(self._bank), (nworld,), device=self._bank.device)
        data = self._env.device_layer.sim.data
        data.qpos[env_mask] = self._bank[idx][env_mask].to(data.qpos.dtype)
        data.qvel[env_mask] = 0.0
        hand = self._env.device_layer.get_device("hand")
        hand.set_ctrl(env_mask, hand.home_ctrl)


# ---------------- 动作 ----------------

# ---------------- 环境配置 ----------------

def rotate_env(n_states: int = 64) -> config.Environment:
    _, nominal = initial_states(n_states)
    proprio = hand_sim.proprio_obs()
    privileged = {
        "joint_vel": config.Obs("hand_state/joint_vel").configure(output_shape=(8,)),
        "object_pos": config.Obs(mdp.obs_object_pos, nominal_pos=nominal).configure(output_shape=(3,)),
        "object_axis": config.Obs(mdp.obs_object_axis).configure(output_shape=(3,)),
        "object_linvel": config.Obs(mdp.obs_object_linvel).configure(output_shape=(3,)),
        "object_angvel": config.Obs(mdp.obs_object_angvel).configure(output_shape=(3,)),
    }

    drop_params = dict(nominal_pos=nominal, max_offset=0.04, drop_height=0.03, max_tilt=np.deg2rad(60.0))
    rewards = {
        "rotate": config.Reward(mdp.reward_rotate, max_angvel=1.0, weight=2.0),
        "object_linvel": config.Reward(mdp.reward_object_linvel, weight=2.0),
        "object_offset": config.Reward(mdp.reward_object_offset, nominal_pos=nominal, weight=2.5),
        "tilt": config.Reward(mdp.reward_tilt, free_tilt=np.deg2rad(35.0), weight=1.0),
        "action_rate": config.Reward(hand_sim.reward_action_rate, weight=0.002),
        "torque": config.Reward(hand_sim.reward_torque, weight=0.02),
        "dropped": config.Reward(mdp.reward_dropped, **drop_params, weight=20.0),
    }
    metrics = {
        "angvel_z": config.Metric(mdp.metric_angvel_z, reduce="mean"),
        "tilt_deg": config.Metric(mdp.metric_tilt_deg, reduce="mean"),
    }

    task_layer = config.TaskLayer(
        command_feature_producers={
            "action_history": config.Component(
                action_history.ActionHistory, key="actions", history_length=2, feature_shape=(8,)),
        },
        command_processors={
            "finger_delta": hand_sim.finger_actions(HOME_FLEX, HOME_ABD),
        },
        rewards=rewards,
        metrics=metrics,
        terminations={"dropped": config.Term(hand_sim.terminate_if, condition=mdp.dropped, **drop_params)},
    )

    devices = {
        **hand_sim.hand_devices(HOME_MOTORS),
        "object": config.Component(
            sim_device.FreeDevice,
            body_name="object",
            joint_name="object",
            measurements=["xpos", "xquat", "joint_vel"],
        ),
    }

    # 指令延迟：辨识值约 20 ms，随机化到 10–40 ms。
    device_layer = config.DeviceLayer(devices=devices, **hand_sim.hand_device_processors(delay=(0.010, 0.040)))

    resetters = {
        "rotate": config.Component(RotateResetter, n_states=n_states),
        "domain_randomization": config.Component(
            DomainRandomizationResetter,
            terms={
                "object_friction": config.Term(
                    model_randomization.randomize_field, field="geom_friction", pattern="object",
                    noise={0: noise.uniform(0.3, 1.0, op="replace")}),
                "hand_friction": config.Term(
                    model_randomization.randomize_field, field="geom_friction", pattern=r"col_.*",
                    noise={0: noise.uniform(0.4, 1.2, op="replace")}),
                "object_mass": config.Term(
                    model_randomization.randomize_field, field="body_mass", pattern="object",
                    noise=noise.uniform(0.012, 0.035, op="replace")),
                "object_size": config.Term(
                    model_randomization.randomize_field, field="geom_size", pattern="object",
                    noise=noise.uniform(0.95, 1.05, op="scale")),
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
            "critic": config.ObsGroup(terms={**proprio, **privileged}, enable_noise=False),
        },
        resetters=resetters,
        nan_termination=True,
        episode_length_secs=10.0,
        sim=config.Sim(control_timestep=CONTROL_DT, simulation_timestep=SIM_DT, nconmax=32, njmax=320),
    )


env_registry.register(ENV_ID, hand_sim.HandRunnerCfg(), env_cfg_fn=rotate_env)
