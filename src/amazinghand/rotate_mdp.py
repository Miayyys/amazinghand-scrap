"""手内转动药瓶任务的观测、奖励、终止条件（纯函数，输入是 reaf 的 features 字典）。

features 里用到的键：
  object/xpos (n,3)、object/xquat (n,4, wxyz)、object/joint_vel (n,6)：自由关节原始 qvel，
    前 3 维是世界系线速度，后 3 维是物体系角速度；
  hand_state/joint_pos、hand_state/joint_vel (n,8)；hand/actuator_force (n,8)；
  actions (n,8)、actions_history (n,H,8)。
"""

import torch


def quat_rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """用单位四元数 q（wxyz）旋转向量 v。"""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def object_axis(features) -> torch.Tensor:
    """药瓶自身轴线（物体系 z 轴）在世界系里的方向。"""
    q = features["object/xquat"]
    return quat_rotate(q, torch.tensor([0.0, 0.0, 1.0], device=q.device).expand(q.shape[0], 3))


def object_angvel_world(features) -> torch.Tensor:
    return quat_rotate(features["object/xquat"], features["object/joint_vel"][:, 3:])


def object_tilt(features) -> torch.Tensor:
    """药瓶轴线和竖直方向的夹角（弧度），不区分瓶口朝上还是朝下。"""
    return torch.arccos(object_axis(features)[:, 2].abs().clamp(max=1.0))


# ---- 观测 ----

def obs_object_pos(features, nominal_pos: tuple[float, float, float]):
    return features["object/xpos"] - torch.tensor(nominal_pos, device=features["object/xpos"].device)


def obs_object_axis(features):
    return object_axis(features)


def obs_object_linvel(features):
    return features["object/joint_vel"][:, :3]


def obs_object_angvel(features):
    return object_angvel_world(features)


# ---- 奖励 ----

def reward_rotate(features, max_angvel: float):
    """绕世界 z 轴的角速度（逆时针为正，从上往下看），截断到 ±max_angvel，再归一化到 [-1, 1]。"""
    return object_angvel_world(features)[:, 2].clamp(-max_angvel, max_angvel) / max_angvel


def reward_object_linvel(features):
    return -torch.linalg.norm(features["object/joint_vel"][:, :3], dim=-1)


def reward_object_offset(features, nominal_pos: tuple[float, float, float]):
    """药瓶在水平面上偏离初始位置的距离（米）。"""
    d = obs_object_pos(features, nominal_pos)[:, :2]
    return -torch.linalg.norm(d, dim=-1)


def reward_tilt(features, free_tilt: float):
    """倾斜超过 free_tilt（弧度）的部分。药瓶靠着手指时本来就斜 20° 左右。"""
    return -(object_tilt(features) - free_tilt).clamp(min=0.0)


def reward_action_rate(features):
    return -torch.sum((features["actions"] - features["actions_history"][:, 0]) ** 2, dim=-1)


def reward_torque(features, torque_limit: float):
    return -torch.sum((features["hand/actuator_force"] / torque_limit) ** 2, dim=-1)


def reward_dropped(features, nominal_pos, max_offset: float, drop_height: float, max_tilt: float):
    return -dropped(features, nominal_pos, max_offset, drop_height, max_tilt).float()


# ---- 终止 ----

def dropped(features, nominal_pos, max_offset: float, drop_height: float, max_tilt: float):
    """药瓶掉落、滑出手心或倒下。"""
    rel = obs_object_pos(features, nominal_pos)
    return (
        (rel[:, 2] < -drop_height)
        | (torch.linalg.norm(rel[:, :2], dim=-1) > max_offset)
        | (object_tilt(features) > max_tilt)
    )


# ---- 指标 ----

def metric_angvel_z(features):
    return object_angvel_world(features)[:, 2]


def metric_tilt_deg(features):
    return torch.rad2deg(object_tilt(features))
