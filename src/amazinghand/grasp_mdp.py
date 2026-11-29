"""递物抓取任务的观测、奖励、终止条件（纯函数，输入是 reaf 的 features 字典）。

features 里用到的键：
  object/xpos、object/xquat：物体在手心参考点（site "palm"）坐标系里的位置和姿态（wxyz）；
  object/joint_vel：物体自由关节的 qvel（世界系线速度、物体系角速度）；
  object_world/xpos、object_world/xquat：物体在世界系里的位置和姿态；
  base/xpos、base/xquat、base/joint_vel：手（hand_mount）的世界系位姿和 qvel；
  handover/phase：0 = 人还拿着，1 = 已松手，2 = 正在甩；handover/hold_pos：递过来时物体在手心系里的位置；
  object_shape/half_extents、object_shape/mass：当前物体的包围盒半边长和质量；
  contacts/found：手指各段和手掌与物体的接触（顺序见 grasp_env.CONTACT_GEOMS）。
"""

import torch

from amazinghand.hand_sim import quat_rotate, quat_rotate_inv

THUMB = (6, 7)  # contacts/found 里拇指（finger4）的两段
FINGERS = ((0, 1), (2, 3), (4, 5))  # 食指、中指、无名指


def _rel_vel(features) -> tuple[torch.Tensor, torch.Tensor]:
    """物体相对手的线速度、角速度，表示在手的坐标系里。"""
    bq, bv = features["base/xquat"], features["base/joint_vel"]
    oq, ov = features["object_world/xquat"], features["object/joint_vel"]
    base_w = quat_rotate(bq, bv[:, 3:])
    r = features["object_world/xpos"] - features["base/xpos"]
    lin = ov[:, :3] - bv[:, :3] - torch.cross(base_w, r, dim=-1)
    ang = quat_rotate(oq, ov[:, 3:]) - base_w
    return quat_rotate_inv(bq, lin), quat_rotate_inv(bq, ang)


def _contact(features) -> torch.Tensor:
    return features["contacts/found"].reshape(features["contacts/found"].shape[0], -1) > 0


def finger_contacts(features) -> tuple[torch.Tensor, torch.Tensor]:
    """拇指是否接触物体，以及其余三指里接触物体的根数。"""
    c = _contact(features)
    thumb = c[:, THUMB[0]] | c[:, THUMB[1]]
    others = sum((c[:, a] | c[:, b]).float() for a, b in FINGERS)
    return thumb, others


def offset_from_hold(features) -> torch.Tensor:
    return torch.linalg.norm(features["object/xpos"] - features["handover/hold_pos"], dim=-1)


# ---- 观测 ----

def obs_object_rot6(features):
    """物体姿态（手心系）的旋转矩阵前两列。"""
    q = features["object/xquat"]
    eye = torch.eye(3, device=q.device)
    return torch.cat([quat_rotate(q, eye[0].expand_as(q[:, 1:])), quat_rotate(q, eye[1].expand_as(q[:, 1:]))], -1)


def obs_object_linvel(features):
    return _rel_vel(features)[0]


def obs_object_angvel(features):
    return _rel_vel(features)[1]


def obs_object_hold_offset(features):
    return features["object/xpos"] - features["handover/hold_pos"]


def obs_contacts(features):
    return _contact(features).float()


def obs_phase(features):
    p = features["handover/phase"].long().reshape(-1)
    return torch.nn.functional.one_hot(p, 3).float()


def obs_base_vel(features):
    return features["base/joint_vel"]


# ---- 奖励 ----

def reward_contact(features):
    """拇指和至少两根手指包住物体时为 1。松手前靠它学会合拢。"""
    thumb, others = finger_contacts(features)
    return 0.5 * thumb.float() + 0.25 * others.clamp(max=2.0)


def reward_hold(features, shake_scale: float):
    """松手后每一步没掉就给分，甩动阶段乘 shake_scale。"""
    phase = features["handover/phase"].reshape(-1)
    return torch.where(phase >= 2, shake_scale, (phase >= 1).float())


def reward_slip(features):
    """松手后物体相对手的速度（m/s），越小抓得越稳。"""
    released = features["handover/phase"].reshape(-1) >= 1
    return -torch.linalg.norm(_rel_vel(features)[0], dim=-1) * released


def reward_dropped(features, max_offset: float):
    return -dropped(features, max_offset).float()


# ---- 终止 ----

def dropped(features, max_offset: float):
    """松手后物体离开递过来时的位置超过 max_offset（米）。"""
    released = features["handover/phase"].reshape(-1) >= 1
    return released & (offset_from_hold(features) > max_offset)


# ---- 指标 ----

def metric_phase(features):
    return features["handover/phase"].reshape(-1)


def metric_thumb_contact(features):
    return finger_contacts(features)[0].float()


def metric_finger_contacts(features):
    return finger_contacts(features)[1]
