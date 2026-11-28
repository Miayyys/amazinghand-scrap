"""手内转动药瓶的 RL 环境（基于 reaf-sim / MuJoCo Playground），导入时注册为 AmazingHandRotate。

- 场景：models/amazinghand/scene_palm_up.xml（底座侧放、手心朝上，药瓶立在手心）。
- 控制：50 Hz。动作是 4 根手指 (flex, abd) 的增量，积分后限幅、换算成 8 个舵机目标角，
  再经过 10–40 ms 的随机延迟下发（辨识出的延迟约 20 ms）。
- 观测：policy 组给 teacher 用，包含本体感知（带噪声和偏置）和特权信息（药瓶状态）；critic 组同样内容、不加噪声。
- 奖励：药瓶绕竖直轴的角速度为主，加上掉落、偏移、倾倒、抖动、力矩的惩罚。
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import mujoco
import numpy as np
import torch
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import rsl_config
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import DomainRandomizationResetter
from reaf.simulation.torch import action_history
from reaf.simulation.torch import environment
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import noise
from reaf.simulation.torch import processors

from amazinghand import rotate_mdp as mdp
from amazinghand.finger_space import ABD_RANGE, FLEX_RANGE, MOTOR_JOINTS, to_motors

ENV_ID = "AmazingHandRotate"
SCENE = Path(__file__).resolve().parents[2] / "models" / "amazinghand" / "scene_palm_up.xml"

CONTROL_DT = 0.02
SIM_DT = 0.002

# 初始手型：食指、中指、无名指弯 25°，拇指 -20°，不侧摆。药瓶会立在手心、靠着手指。
HOME_FLEX = np.deg2rad([25.0, 25.0, 25.0, -20.0])
HOME_ABD = np.zeros(4)
HOME_MOTORS = to_motors(HOME_FLEX, HOME_ABD)

ACTION_SCALE = 0.06  # 每步 flex/abd 最多变化 0.06 rad（3 rad/s）
TORQUE_LIMIT = 0.0974  # 辨识出的舵机力矩上限（robot.xml 的 scs0009 类）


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

class FingerDeltaActions(processors.DeltaActions):
    """在 (flex×4, abd×4) 空间里积分增量动作并限幅，再换算成 8 个舵机角。

    在 flex/abd 空间限幅，才能挡住"两个舵机各自没超限、组合起来手指往后翻"的姿态。
    """

    def process_commands(self, consumed_commands):  # pyrefly: ignore[bad-override]
        out = super().process_commands(consumed_commands)
        fa = out[self._output_key]
        flex, abd = fa[..., :4], fa[..., 4:]
        motors = torch.empty_like(fa)
        motors[..., 0::2] = flex + abd
        motors[..., 1::2] = -flex + abd
        return {self._output_key: motors}


# ---------------- 环境配置 ----------------

def rotate_env(n_states: int = 64) -> config.Environment:
    _, nominal = initial_states(n_states)
    motor_pattern = r"finger\d_motor\d"

    proprio = {
        "joint_pos": config.Obs("hand_state/joint_pos").configure(
            noise=noise.uniform(-0.01, 0.01), output_shape=(8,), history_length=3),
        "actions": config.Obs("actions").configure(output_shape=(8,), history_length=3),
    }
    privileged = {
        "joint_vel": config.Obs("hand_state/joint_vel").configure(output_shape=(8,)),
        "object_pos": config.Obs(mdp.obs_object_pos, nominal_pos=nominal).configure(output_shape=(3,)),
        "object_axis": config.Obs(mdp.obs_object_axis).configure(output_shape=(3,)),
        "object_linvel": config.Obs(mdp.obs_object_linvel).configure(output_shape=(3,)),
        "object_angvel": config.Obs(mdp.obs_object_angvel).configure(output_shape=(3,)),
    }

    drop_params = dict(nominal_pos=nominal, max_offset=0.04, drop_height=0.03, max_tilt=np.deg2rad(60.0))
    rewards = {
        "rotate": config.Reward(mdp.reward_rotate, max_angvel=1.0, weight=1.0),
        "object_linvel": config.Reward(mdp.reward_object_linvel, weight=2.0),
        "object_offset": config.Reward(mdp.reward_object_offset, nominal_pos=nominal, weight=5.0),
        "tilt": config.Reward(mdp.reward_tilt, free_tilt=np.deg2rad(35.0), weight=1.0),
        "action_rate": config.Reward(mdp.reward_action_rate, weight=0.002),
        "torque": config.Reward(mdp.reward_torque, torque_limit=TORQUE_LIMIT, weight=0.02),
        "dropped": config.Reward(mdp.reward_dropped, **drop_params, weight=20.0),
    }
    metrics = {
        "angvel_z": config.Metric(mdp.metric_angvel_z, reduce="mean"),
        "tilt_deg": config.Metric(mdp.metric_tilt_deg, reduce="mean"),
    }

    home_fa = np.concatenate([HOME_FLEX, HOME_ABD])
    fa_min = np.concatenate([np.full(4, FLEX_RANGE[0]), np.full(4, ABD_RANGE[0])])
    fa_max = np.concatenate([np.full(4, FLEX_RANGE[1]), np.full(4, ABD_RANGE[1])])

    task_layer = config.TaskLayer(
        command_feature_producers={
            "action_history": config.Component(
                action_history.ActionHistory, key="actions", history_length=2, feature_shape=(8,)),
        },
        command_processors={
            "finger_delta": config.Component(
                FingerDeltaActions,
                output_key="hand/ctrl",
                scale=ACTION_SCALE,
                offset=home_fa.tolist(),
                action_clip=1.0,
                clip=(fa_min.tolist(), fa_max.tolist()),
            ),
        },
        rewards=rewards,
        metrics=metrics,
        terminations={"dropped": config.Term(mdp.dropped, **drop_params)},
    )

    devices = {
        "hand_state": config.Component(
            sim_device.ArticulatedDevice,
            joint_names=MOTOR_JOINTS,
            home_qpos=HOME_MOTORS.tolist(),
            measurements=["joint_pos", "joint_vel"],
        ),
        "hand": config.Component(
            sim_device.ActuatorDevice,
            targets=MOTOR_JOINTS,
            home_ctrl=HOME_MOTORS.tolist(),
            measurements=["actuator_force"],
        ),
        "object": config.Component(
            sim_device.FreeDevice,
            body_name="object",
            joint_name="object",
            measurements=["xpos", "xquat", "joint_vel"],
        ),
    }

    device_layer = config.DeviceLayer(
        devices=devices,
        command_processors={
            # 指令延迟：辨识值约 20 ms，随机化到 10–40 ms。
            "control_delay": config.Component(
                processors.StochasticSubstepCommands, keys="hand/ctrl", delay=(0.010, 0.040)),
        },
        substep_measurement_processors={
            # 舵机角读数：每回合固定偏置 ±1.7°（真机个别舵机有 1–2° 稳态误差），加少量噪声。
            "joint_pos_noise": config.Component(
                processors.StochasticSubstepMeasurements,
                keys="hand_state/joint_pos",
                bias=noise.uniform(-0.03, 0.03),
                noise=noise.uniform(-0.005, 0.005),
            ),
        },
    )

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
                "actuator_gains": config.Term(
                    model_randomization.randomize_actuator_gains, pattern=motor_pattern,
                    kp_noise=noise.uniform(0.8, 1.2, op="scale"),
                    kd_noise=noise.uniform(0.8, 1.2, op="scale")),
                "actuator_forcerange": config.Term(
                    model_randomization.randomize_field, field="actuator_forcerange", pattern=motor_pattern,
                    noise=noise.uniform(0.8, 1.2, op="scale")),
                "motor_damping": config.Term(
                    model_randomization.randomize_field, field="dof_damping", pattern=motor_pattern,
                    noise=noise.uniform(0.8, 1.2, op="scale")),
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


@dataclasses.dataclass
class RotateRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
    obs_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=lambda: {"actor": ["policy"], "critic": ["critic"]})
    nworld: int = 4096
    max_iterations: int = 1500
    num_steps_per_env: int = 24
    save_interval: int = 100

    def __post_init__(self):
        for net in (self.actor, self.critic):
            net.hidden_dims = (512, 256, 128)
            net.obs_normalization = True
            net.activation = "elu"
        self.actor.distribution_cfg = rsl_config.RslRlDistributionCfg(init_std=1.0)
        a = self.algorithm
        a.value_loss_coef = 1.0
        a.use_clipped_value_loss = True
        a.clip_param = 0.2
        a.entropy_coef = 0.005
        a.num_learning_epochs = 5
        a.num_mini_batches = 4
        a.learning_rate = 1e-3
        a.schedule = "adaptive"
        a.gamma = 0.99
        a.lam = 0.95
        a.desired_kl = 0.01
        a.max_grad_norm = 1.0


env_registry.register(ENV_ID, RotateRunnerCfg(), env_cfg_fn=rotate_env)
