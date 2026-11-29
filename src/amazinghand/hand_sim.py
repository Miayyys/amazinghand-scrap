"""各个 RL 环境共用的手部仿真配置：动作处理、舵机设备、延迟和噪声、执行器域随机化、通用奖励。

舵机参数来自阶段 1 的系统辨识（models/amazinghand/robot.xml 的 scs0009 类）。
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from mujoco_playground._src.rl.rsl_rl import rsl_config
from reaf.simulation import torch as sim_device
from reaf.simulation.torch import flat_scene as config
from reaf.simulation.torch import model_randomization
from reaf.simulation.torch import noise
from reaf.simulation.torch import TerminationResult
from reaf.simulation.torch import processors

from amazinghand.finger_space import ABD_RANGE, FLEX_RANGE, MOTOR_JOINTS

CONTROL_DT = 0.02
SIM_DT = 0.002
ACTION_SCALE = 0.06  # 每步 flex/abd 最多变化 0.06 rad（3 rad/s）
TORQUE_LIMIT = 0.0974  # 辨识出的舵机力矩上限
MOTOR_PATTERN = r"finger\d_motor\d"


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """用单位四元数 q（wxyz）旋转向量 v。"""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def quat_rotate_inv(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """用 q 的共轭旋转 v，也就是把世界系向量换到 q 表示的坐标系里。"""
    return quat_rotate(torch.cat([q[..., :1], -q[..., 1:]], dim=-1), v)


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


def finger_actions(home_flex: np.ndarray, home_abd: np.ndarray) -> config.Component:
    """动作处理器：增量动作从 home 姿态开始积分。"""
    home_fa = np.concatenate([home_flex, home_abd])
    fa_min = np.concatenate([np.full(4, FLEX_RANGE[0]), np.full(4, ABD_RANGE[0])])
    fa_max = np.concatenate([np.full(4, FLEX_RANGE[1]), np.full(4, ABD_RANGE[1])])
    return config.Component(
        FingerDeltaActions,
        output_key="hand/ctrl",
        scale=ACTION_SCALE,
        offset=home_fa.tolist(),
        action_clip=1.0,
        clip=(fa_min.tolist(), fa_max.tolist()),
    )


def hand_devices(home_motors: np.ndarray) -> dict[str, config.Component]:
    return {
        "hand_state": config.Component(
            sim_device.ArticulatedDevice,
            joint_names=MOTOR_JOINTS,
            home_qpos=home_motors.tolist(),
            measurements=["joint_pos", "joint_vel"],
        ),
        "hand": config.Component(
            sim_device.ActuatorDevice,
            targets=MOTOR_JOINTS,
            home_ctrl=home_motors.tolist(),
            measurements=["actuator_force"],
        ),
    }


def hand_device_processors(delay: tuple[float, float]) -> dict[str, dict[str, config.Component]]:
    """指令延迟和舵机角读数噪声，返回 DeviceLayer 的两个处理器字典。"""
    return {
        "command_processors": {
            "control_delay": config.Component(
                processors.StochasticSubstepCommands, keys="hand/ctrl", delay=delay),
        },
        "substep_measurement_processors": {
            # 舵机角读数：每回合固定偏置 ±1.7°（真机个别舵机有 1–2° 稳态误差），加少量噪声。
            "joint_pos_noise": config.Component(
                processors.StochasticSubstepMeasurements,
                keys="hand_state/joint_pos",
                bias=noise.uniform(-0.03, 0.03),
                noise=noise.uniform(-0.005, 0.005),
            ),
        },
    }


def actuator_randomization() -> dict[str, config.Term]:
    """舵机参数在辨识值上下 ±20%。"""
    return {
        "actuator_gains": config.Term(
            model_randomization.randomize_actuator_gains, pattern=MOTOR_PATTERN,
            kp_noise=noise.uniform(0.8, 1.2, op="scale"),
            kd_noise=noise.uniform(0.8, 1.2, op="scale")),
        "actuator_forcerange": config.Term(
            model_randomization.randomize_field, field="actuator_forcerange", pattern=MOTOR_PATTERN,
            noise=noise.uniform(0.8, 1.2, op="scale")),
        "motor_damping": config.Term(
            model_randomization.randomize_field, field="dof_damping", pattern=MOTOR_PATTERN,
            noise=noise.uniform(0.8, 1.2, op="scale")),
    }


def proprio_obs() -> dict[str, config.Obs]:
    """本体感知：舵机角（带噪声）和历史动作，各 3 步历史。"""
    return {
        "joint_pos": config.Obs("hand_state/joint_pos").configure(
            noise=noise.uniform(-0.01, 0.01), output_shape=(8,), history_length=3),
        "actions": config.Obs("actions").configure(output_shape=(8,), history_length=3),
    }


# ---- 通用奖励 ----

def reward_action_rate(features):
    return -torch.sum((features["actions"] - features["actions_history"][:, 0]) ** 2, dim=-1)


def reward_action_overshoot(features):
    """网络输出超出 ±1 的部分。环境会截断，不罚的话策略会把输出推得很大，变成开关式控制。"""
    return -torch.sum((features["actions"].abs() - 1.0).clamp(min=0.0) ** 2, dim=-1)


def reward_torque(features, torque_limit: float = TORQUE_LIMIT, free_fraction: float = 0.0):
    """舵机力矩惩罚。free_fraction 以下的力矩不罚：握东西本来就要持续用力，只罚接近堵转的部分
    （SCS0009 长时间堵转会发热）。"""
    load = (features["hand/actuator_force"].abs() / torque_limit - free_fraction).clamp(min=0.0)
    return -torch.sum(load**2, dim=-1)


def terminate_if(features, condition, **params):
    """把布尔条件 condition(features, **params) 换成 reaf 的"真正结束"（TERMINATE）。

    终止项要返回 TerminationResult：1 是 TRUNCATE（时间到，PPO 会接着估计后面的价值），2 才是 TERMINATE。
    直接返回布尔值的话 True 会被当成 1，掉落就被当成了时间到，策略感受不到掉落后拿不到后面的奖励。
    """
    return condition(features, **params).to(torch.int32) * int(TerminationResult.TERMINATE)


@dataclasses.dataclass
class ClampedGaussianCfg(rsl_config.RslRlDistributionCfg):
    """高斯动作分布，标准差限制在 std_range 内（rsl-rl 的 GaussianDistribution 支持这个参数）。"""
    std_range: tuple[float, float] = (0.05, 1.0)


@dataclasses.dataclass
class HandRunnerCfg(rsl_config.RslRlOnPolicyRunnerCfg):
    """两个任务共用的 PPO 设置。"""
    obs_groups: dict[str, list[str]] = dataclasses.field(
        default_factory=lambda: {"actor": ["policy"], "critic": ["critic"]})
    nworld: int = 4096
    max_iterations: int = 1500
    num_steps_per_env: int = 24
    save_interval: int = 50

    def __post_init__(self):
        for net in (self.actor, self.critic):
            net.hidden_dims = (512, 256, 128)
            net.obs_normalization = True
            net.activation = "elu"
        # 探索噪声从 0.6 开始，最大 1.0。不限制的话，熵奖励会把噪声越推越大（抓取第一次训练从 1.0 涨到 2.2），
        # 动作大多超出 ±1 被截断，变成开关式控制。
        self.actor.distribution_cfg = ClampedGaussianCfg(init_std=0.6, std_range=(0.05, 1.0))
        a = self.algorithm
        a.value_loss_coef = 1.0
        a.use_clipped_value_loss = True
        a.clip_param = 0.2
        a.entropy_coef = 0.001
        a.num_learning_epochs = 5
        a.num_mini_batches = 4
        a.learning_rate = 1e-3
        a.schedule = "adaptive"
        a.gamma = 0.99
        a.lam = 0.95
        a.desired_kl = 0.01
        a.max_grad_norm = 1.0
