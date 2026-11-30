"""递物抓取任务的观测、奖励、终止条件（纯函数，输入是 reaf 的 features 字典）。

features 里用到的键：
  object/xpos、object/xquat：物体在手心参考点（site "palm"）坐标系里的位置和姿态（wxyz）；
  object/joint_vel：物体自由关节的 qvel（世界系线速度、物体系角速度）；
  object_world/xpos、object_world/xquat：物体在世界系里的位置和姿态；
  base/xpos、base/xquat、base/joint_vel：手（hand_mount）的世界系位姿和 qvel；
  handover/phase：0 = 人还拿着，1 = 已松手，2 = 正在搬运；handover/hold_pos：递过来时物体在手心系里的位置；
  object_shape/half_extents、object_shape/mass：当前物体的包围盒半边长和质量；
  contacts/found、contacts/force：手指各段和手掌与物体的接触，以及每段对物体的合力（世界系，
    顺序见 grasp_env.CONTACT_GEOMS）；
  contact_time：每段持续接触了多少秒（一离开就清零）；
  handover/level、handover/severity：搬运课程等级，以及本回合的搬运强度（0–1）；
  hand_state/joint_pos：8 个舵机角（仿真执行器顺序）。
"""

import torch

from amazinghand.hand_sim import quat_rotate, quat_rotate_inv

THUMB = (6, 7)  # contacts/found 里拇指（finger4）的两段
FINGERS = ((0, 1), (2, 3), (4, 5))  # 食指、中指、无名指
PALM = 8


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


def contact_settled(features, settle_time: float) -> torch.Tensor:
    """每段接触持续了多久，按 settle_time 归一化到 [0, 1]：刚碰到是 0，贴住 settle_time 秒以上是 1。"""
    return (features["contact_time"] / settle_time).clamp(max=1.0)


def opposition(features) -> torch.Tensor:
    """拇指和其余部位（三指和手掌）对物体的合力方向相反的程度，0–1。

    两边对着用力才能把物体夹住；四指都贴在同一侧时这一项是 0。两组力用的是同一个传感器约定，
    所以符号约定不影响点积。
    """
    f = features["contacts/force"]
    thumb = f[:, list(THUMB)].sum(1)
    others = f[:, [i for i in range(f.shape[1]) if i not in THUMB]].sum(1)
    tn, on = torch.linalg.norm(thumb, dim=-1), torch.linalg.norm(others, dim=-1)
    cos = (thumb * others).sum(-1) / (tn * on).clamp(min=1e-6)
    return (-cos).clamp(min=0.0) * ((tn > 1e-3) & (on > 1e-3)).float()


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


def obs_contact_time(features, settle_time: float):
    return contact_settled(features, settle_time)


def obs_contact_force(features, scale: float = 1.0):
    """各段对物体的合力（换到手的坐标系），除以 scale（牛）。"""
    f = features["contacts/force"]
    bq = features["base/xquat"][:, None].expand(-1, f.shape[1], -1)
    return quat_rotate_inv(bq, f).reshape(f.shape[0], -1) / scale


def obs_gravity(features):
    """重力方向（单位向量）在手的坐标系里。"""
    bq = features["base/xquat"]
    g = torch.tensor([0.0, 0.0, -1.0], device=bq.device).expand(bq.shape[0], 3)
    return quat_rotate_inv(bq, g)


def obs_base_angvel(features):
    """手的角速度（自由关节 qvel 的角速度部分本来就在手的坐标系里）。"""
    return features["base/joint_vel"][:, 3:]


def obs_base_linvel(features):
    return quat_rotate_inv(features["base/xquat"], features["base/joint_vel"][:, :3])


def obs_phase(features):
    p = features["handover/phase"].long().reshape(-1)
    return torch.nn.functional.one_hot(p, 3).float()


def obs_base_vel(features):
    return features["base/joint_vel"]


# ---- 奖励 ----

def reward_contact(features, settle_time: float):
    """接触奖励，0–1，每段按持续接触时间算（刚碰到不算满分，贴住 settle_time 秒才满分）：
    - 0.4：拇指（两段取较好的）；
    - 0.4：食指、中指、无名指各自贴住的程度取平均；
    - 0.2：9 个部位（8 段手指和手掌）贴住的平均，贴住的部位越多分越高，相当于贴合面积。
    """
    s = contact_settled(features, settle_time)
    thumb = s[:, list(THUMB)].amax(1)
    fingers = torch.stack([s[:, [a, b]].amax(1) for a, b in FINGERS], 1).mean(1)
    return 0.4 * thumb + 0.4 * fingers + 0.2 * s.mean(1)


def reward_opposition(features, settle_time: float):
    """拇指和其余部位从两边夹住物体（合力方向相反），乘上两边都贴稳的程度。"""
    s = contact_settled(features, settle_time)
    thumb = s[:, list(THUMB)].amax(1)
    others = s[:, [i for i in range(s.shape[1]) if i not in THUMB]].amax(1)
    return opposition(features) * torch.minimum(thumb, others)


def reward_hold(features, carry_bonus: float):
    """松手后每一步没掉就给 1 分；搬运阶段给 1 + carry_bonus × 本回合搬运强度，搬得越猛分越高。"""
    phase = features["handover/phase"].reshape(-1)
    carry = 1.0 + carry_bonus * features["handover/severity"].reshape(-1)
    return torch.where(phase >= 2, carry, (phase >= 1).float())


def reward_slip(features):
    """松手后物体相对手的速度（m/s），越小抓得越稳。"""
    released = features["handover/phase"].reshape(-1) >= 1
    return -torch.linalg.norm(_rel_vel(features)[0], dim=-1) * released


def reward_idle_fingers(features, home_flex: float, max_flex: float):
    """食指、中指、无名指里没碰到物体的手指弯了多少（从张开 home_flex 到握满 max_flex 记 0–1），三指求和取负。
    小物体捏在拇指和食指之间时，中指、无名指用不着，就别跟着握。"""
    q = features["hand_state/joint_pos"]
    flex = (q[:, 0:6:2] - q[:, 1:6:2]) / 2  # 舵机顺序 [f1m1, f1m2, f2m1, ...]，flex = (m1 - m2) / 2
    c = _contact(features)
    touching = torch.stack([c[:, a] | c[:, b] for a, b in FINGERS], 1)
    bend = ((flex - home_flex) / (max_flex - home_flex)).clamp(0.0, 1.0)
    return -(bend * ~touching).sum(1)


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


def metric_segments_in_contact(features):
    return _contact(features).float().sum(1)


def metric_opposition(features):
    return opposition(features)


def metric_carry_level(features):
    return features["handover/level"].reshape(-1)


def metric_carry_severity(features):
    return features["handover/severity"].reshape(-1)
