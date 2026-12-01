"""评估抓取策略：每个世界跑一个完整回合，按物体种类、搬运强度统计掉落率，可选录视频。

用法：uv run python scripts/eval_grasp.py runs/grasp_teacher [--nworld 1024] [--level 1.0] [--video out.mp4]
      uv run python scripts/eval_grasp.py runs/student --student   # 评估看分割图的 student
检查点可以是文件或目录（取最新的）。视频是前 4 个世界拼在一起。
--level 固定搬运课程等级（每回合强度在 [0, level] 里均匀取），默认 1 即最强一档。
"""

import argparse
import dataclasses
import os
from itertools import pairwise
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco
import numpy as np
import torch
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint, vecenv_wrapper
from rsl_rl import runners

from amazinghand import grasp_env, student
from amazinghand.grasp_mdp import FINGERS, THUMB, finger_contacts
from amazinghand.grasp_objects import KINDS, object_library

PHASES = ("松手前", "松手后、搬运前", "搬运中")
RENDER_FIELDS = ("geom_size", "geom_pos", "geom_quat", "geom_rgba", "geom_rbound", "geom_aabb")


def _table(title, labels, groups, dropped, drop_phase):
    print(f"\n{title}")
    print(f"  {'':16s} {'数量':>5s} {'掉落率':>7s}   掉在：" + " / ".join(PHASES))
    for lab, g in zip(labels, groups):
        if g.sum() == 0:
            continue
        d = dropped & g
        by_phase = " / ".join(f"{(d & (drop_phase == p)).sum() / g.sum():4.0%}" for p in range(3))
        print(f"  {lab:16s} {g.sum():5d} {d.sum() / g.sum():7.0%}   {by_phase}")


class Renderer:
    """把 GPU 上前几个世界的状态（含各自的物体几何和 mocap）拷到 CPU 模型里渲染。"""

    def __init__(self, sim, nworld, n_view=4, size=240):
        self.sim, self.nworld, self.n_view = sim, nworld, n_view
        self.model = sim.mj_model
        self.data = mujoco.MjData(self.model)
        self.r = mujoco.Renderer(self.model, size, size)
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.45, 150.0, -15.0
        self.frames = []

    def capture(self):
        m, d, s = self.model, self.data, self.sim
        row = []
        for w in range(self.n_view):
            for f in RENDER_FIELDS:
                arr = getattr(s.model, f)
                getattr(m, f)[:] = (arr[w] if arr.shape[0] == self.nworld else arr[0]).cpu().numpy().reshape(
                    getattr(m, f).shape)
            d.qpos[:] = s.data.qpos[w].cpu().numpy()
            d.mocap_pos[:] = s.data.mocap_pos[w].cpu().numpy()
            d.mocap_quat[:] = s.data.mocap_quat[w].cpu().numpy()
            mujoco.mj_forward(m, d)
            self.cam.lookat[:] = d.site("palm").xpos  # 镜头跟着手心，搬运时手不会出画
            self.r.update_scene(d, self.cam)
            row.append(self.r.render())
        self.frames.append(np.concatenate(row, 1))


def grasp_table(size, pinch_zone, long_tilt, kind, dropped, seg_frac, pinch_frac, n_rel):
    """按递物位置、物体大小和朝向看抓法：松手后（没掉的时候）各手指接触物体的时间比例，以及只用拇指+食指的比例。
    朝向看物体最长的轴：和竖直方向夹角 < 30° 算竖着，> 60° 算横着。最后按物体种类各列一行。"""
    print("\n抓法（松手后各手指接触物体的时间比例；捏 = 只有拇指和食指碰着）")
    print(f"  {'':22s} {'数量':>5s} {'掉落率':>6s}   {'拇指':>5s} {'食指':>5s} {'中指':>5s} {'无名指':>5s}   {'捏':>5s}")
    groups = [("对捏位置", pinch_zone)]
    edges = [0, 30, 45, 80, 200]
    groups += [(f"手心前 {lo}–{hi} mm", ~pinch_zone & (size > lo) & (size <= hi)) for lo, hi in pairwise(edges)]
    big = ~pinch_zone & (size > 45)
    groups += [("手心前 >45 mm 竖着", big & (long_tilt < 30)), ("手心前 >45 mm 横着", big & (long_tilt > 60))]
    groups += [(k, kind == i) for i, k in enumerate(KINDS)]
    tool = kind == KINDS.index("tool")
    groups += [("tool 竖着", tool & (long_tilt < 30)), ("tool 横着", tool & (long_tilt > 60))]
    for name, g in groups:
        if g.sum() == 0:
            continue
        w = g & (n_rel > 0)
        f = seg_frac[w].mean(0) if w.any() else np.full(4, np.nan)
        pf = pinch_frac[w].mean() if w.any() else np.nan
        print(f"  {name:20s} {g.sum():5d} {dropped[g].mean():6.0%}   {f[3]:5.0%} {f[0]:5.0%} {f[1]:5.0%} {f[2]:5.0%}"
              f"   {pf:5.0%}")


def load_env_and_policy(ckpt: str, nworld: int, level: float, device: str = "cuda:0"):
    """建环境、加载策略，并把搬运课程固定在 level。ckpt 可以是文件或目录（取最新的）。"""
    path = Path(ckpt)
    if path.is_dir():
        path = Path(checkpoint.get_latest_checkpoint(path))
    entry = env_registry.get(grasp_env.ENV_ID)
    cfg = entry.runner_cfg
    cfg.nworld = nworld
    env = vecenv_wrapper.RslRlVecEnvWrapper(
        entry.env_builder(nworld=nworld, device=device), clip_actions=cfg.clip_actions, cfg=cfg.vecenv_wrapper_cfg)
    runner = runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device=device)
    runner.load(str(path), map_location=device)
    reaf = env.unwrapped
    resetter = next(r for r in reaf._environment_reset._resetters if isinstance(r, grasp_env.GraspResetter))
    resetter.level, resetter.adaptive = level, False
    return path, env, runner.get_inference_policy(device=device)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--video", default=None)
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--student", action="store_true", help="ckpt 是 train_student.py 存的 student")
    ap.add_argument("--image", default="normal", choices=["normal", "no_object", "blank"],
                    help="student 对照实验：物体通道清零（no_object）或整幅图清零（blank）")
    args = ap.parse_args()

    device, n = "cuda:0", args.nworld
    if args.student:
        path = Path(args.ckpt)
        if path.is_dir():
            path = max(path.glob("student_*.pt"), key=lambda f: int(f.stem.split("_")[1]))
        teacher = torch.load(path, map_location=device)["teacher"]
        _, env, _ = load_env_and_policy(teacher, n, args.level, device)
        policy = student.StudentAgent(env.unwrapped.device_layer.sim, student.load_student(path, device), seed=123,
                                      image=args.image)
        ckpt = path
    else:
        ckpt, env, policy = load_env_and_policy(args.ckpt, n, args.level, device)
    reaf = env.unwrapped
    layer = reaf.device_layer
    sim = layer.sim
    shape_dev, ho = layer.get_device("object_shape"), layer.get_device("handover")
    contacts_dev = layer.get_device("contacts")

    obs, _ = env.reset()
    # 记下第一个回合的参数（之后结束的世界会自动重置，参数会变）
    lib = object_library()
    kind = np.array([KINDS.index(lib.kinds[i]) for i in shape_dev.asset_index.cpu().numpy()])
    mass = lib.masses[shape_dev.asset_index.cpu().numpy()] * 1000
    size = lib.half_extents[shape_dev.asset_index.cpu().numpy()].max(1) * 2000
    severity = ho.severity[:, 0].cpu().numpy()
    tilt = np.rad2deg(ho.max_angle.cpu().numpy())
    pinch_zone = ho.pinch.cpu().numpy() > 0.5
    # 递过来时物体最长的轴和竖直方向的夹角（度）
    q = sim.data.xquat[:, sim.mj_model.body("object").id]
    R = grasp_env._quat_to_mat(q.float())
    long_axis = shape_dev.axis_sizes.argmax(-1)
    up = R[torch.arange(n, device=device), 2, long_axis].abs().clamp(max=1.0)
    long_tilt = np.rad2deg(torch.acos(up).cpu().numpy())

    steps = int(grasp_env.EPISODE_SECS / grasp_env.CONTROL_DT)
    alive = torch.ones(n, dtype=torch.bool, device=device)
    dropped = torch.zeros(n, dtype=torch.bool, device=device)
    drop_phase = torch.full((n,), -1, device=device)
    thumb_rel, others_rel, n_rel = (torch.zeros(n, device=device) for _ in range(3))
    seg_rel = torch.zeros(n, 4, device=device)  # 松手后每根手指（食指、中指、无名指、拇指）接触物体的步数
    pinch_rel = torch.zeros(n, device=device)  # 只有拇指和食指碰着物体的步数
    grasped = torch.zeros(n, device=device)  # 人是因为手抓稳了才松手（1）还是等到超时（0）
    t_release = torch.zeros(n, device=device)
    acts = []
    renderer = Renderer(sim, n) if args.video else None
    with torch.inference_mode():
        for k in range(steps):
            phase = ho._phase[:, 0].clone()
            grasped = torch.where(alive, ho.grasped, grasped)
            t_release = torch.where(alive, ho.t_release, t_release)
            a = policy(obs)
            obs, _, dones, extras = env.step(a)
            if args.student:
                policy.reset(dones)
            acts.append(a[alive].cpu().numpy())
            # 掉落是 TERMINATE（time_outs 为假）；回合时间到是 TRUNCATE（time_outs 为真）
            done = dones.bool()
            newly = alive & done & ~extras["time_outs"].bool()
            dropped |= newly
            drop_phase = torch.where(newly, phase.long(), drop_phase)
            alive &= ~done
            # 松手后、还没掉的世界里手指的接触情况
            live = alive & (ho._phase[:, 0] >= 1)
            found = contacts_dev.get_measurements(sim)["contacts/found"]
            thumb, others = finger_contacts({"contacts/found": found})
            c = found.reshape(n, -1) > 0
            per = torch.stack([c[:, a] | c[:, b] for a, b in (*FINGERS, THUMB)], 1).float()
            seg_rel += per * live[:, None]
            pinch_rel += (per[:, 3] * per[:, 0] * (1 - per[:, 1]) * (1 - per[:, 2])) * live
            thumb_rel += thumb.float() * live
            others_rel += others * live
            n_rel += live.float()
            if renderer and k % 2 == 0:
                renderer.capture()

    dropped, drop_phase = dropped.cpu().numpy(), drop_phase.cpu().numpy()
    print(f"检查点：{ckpt}，{n} 个世界各一个回合（{grasp_env.EPISODE_SECS:.0f} 秒）")
    print(f"总掉落率 {dropped.mean():.0%}；掉在 " + "、".join(
        f"{name} {(drop_phase == p).mean():.0%}" for p, name in enumerate(PHASES)))
    grasped, t_release = grasped.cpu().numpy() > 0.5, t_release.cpu().numpy()
    for name, g in (("手抓稳后松手", grasped), ("等到超时才松手", ~grasped)):
        if g.any():
            print(f"{name} {g.mean():.0%}（松手时间中位 {np.median(t_release[g]):.1f} 秒），其中掉落 {dropped[g].mean():.0%}")
    m = n_rel.clamp(min=1)
    print(f"松手后没掉的时候：拇指接触 {(thumb_rel / m).mean():.0%} 的时间，其余手指平均 "
          f"{(others_rel / m).mean():.2f} 根")

    grasp_table(size, pinch_zone, long_tilt, kind, dropped, (seg_rel / m[:, None]).cpu().numpy(),
                (pinch_rel / m).cpu().numpy(), n_rel.cpu().numpy())
    _table("按物体种类", KINDS, [kind == i for i in range(len(KINDS))], dropped, drop_phase)
    edges = [0, 0.2, 0.4, 0.6, 0.8, 1.01]
    _table("按搬运强度", [f"{lo}–{hi}" for lo, hi in pairwise(edges)],
           [(severity >= lo) & (severity < hi) for lo, hi in pairwise(edges)], dropped, drop_phase)
    te = [0, 15, 30, 60, 90, 135, 181]
    _table("按搬运时最大转角（°）", [f"{lo}–{hi}" for lo, hi in pairwise(te)],
           [(tilt >= lo) & (tilt < hi) for lo, hi in pairwise(te)], dropped, drop_phase)
    se = [0, 60, 80, 100, 130, 200]
    _table("按最大边长（mm）", [f"{lo}–{hi}" for lo, hi in pairwise(se)],
           [(size >= lo) & (size < hi) for lo, hi in pairwise(se)], dropped, drop_phase)
    me = [0, 30, 60, 120, 200, 300]
    _table("按质量（g）", [f"{lo}–{hi}" for lo, hi in pairwise(me)],
           [(mass >= lo) & (mass < hi) for lo, hi in pairwise(me)], dropped, drop_phase)

    act = np.concatenate(acts)
    print(f"\n动作：网络原始输出 |a| 均值 {np.abs(act).mean():.2f}，{(np.abs(act) > 1).mean():.0%} 超出 ±1")

    if renderer:
        imageio.mimsave(args.video, renderer.frames, fps=25)
        print(f"视频：{args.video}（前 4 个世界）")


if __name__ == "__main__":
    main()
