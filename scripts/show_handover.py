"""看仿真里人是怎么递物、手是怎么抓的：一次重置很多个世界，把各自的物体和手拼成网格。

用法：
  uv run python scripts/show_handover.py [--n 24] [--out data/handover.png] [--kind tool]
      只看递物瞬间（人还拿着物体，手张开）。--kind 只挑某一种物体。
  uv run python scripts/show_handover.py --ckpt runs/grasp_teacher [--per_kind 3] [--pick best --n 12]
      [--out data/handover.mp4]
      用 teacher 跑完整回合（递物、松手、甩动，8 秒），存成网格视频。每种物体挑 --per_kind 个世界，--pick 决定放哪些：
        all  全放；
        held 只放整个回合没掉的；
        best 只放握得像人的：甩动时拇指一直压着，再加至少两根手指（对捏点的小物体可以只用食指），
             而且从食指往外连续（不要中指翘着、食指和无名指在握），
             物体在手里晃得不多（位移 mm + 0.2 × 转角° 不超过 15），按这个值从小到大排。
      held、best 都按种类轮流挑 --n 个（做展示用）。--level 是甩动强度上限。
镜头跟着手心，甩动时手不会出画。每格左上角写物体种类和最大边长（pinch 表示递到拇指和食指的对捏点），
左下角写当前阶段：hand-over（人拿着）、released（人松手了）、shaking（甩动中）、DROPPED（掉了）。
"""

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import imageio
import mujoco
import numpy as np
import torch
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import vecenv_wrapper

from amazinghand import grasp_env
from amazinghand.grasp_mdp import FINGERS, THUMB
from amazinghand.grasp_objects import KINDS, object_library
from eval_grasp import RENDER_FIELDS, load_env_and_policy

PHASE_TEXT = ("hand-over", "released", "shaking")


def render_world(sim, nworld, w, model, data, r, cam):
    for f in RENDER_FIELDS:
        arr = getattr(sim.model, f)
        getattr(model, f)[:] = (arr[w] if arr.shape[0] == nworld else arr[0]).cpu().numpy().reshape(
            getattr(model, f).shape)
    data.qpos[:] = sim.data.qpos[w].cpu().numpy()
    data.mocap_pos[:] = sim.data.mocap_pos[w].cpu().numpy()
    data.mocap_quat[:] = sim.data.mocap_quat[w].cpu().numpy()
    mujoco.mj_forward(model, data)
    cam.lookat[:] = data.site("palm").xpos + [0.02, 0, 0.01]
    r.update_scene(data, cam)
    return r.render()[:, :, ::-1].copy()


def put_text(img, text, org, color=(255, 255, 255), scale=0.45):
    for c, th in (((0, 0, 0), 3), (color, 1)):
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, c, th, cv2.LINE_AA)


def tile_grid(tiles, cols):
    tiles = list(tiles)
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    return np.concatenate([np.concatenate(tiles[k:k + cols], 1) for k in range(0, len(tiles), cols)], 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24, help="显示多少个世界")
    ap.add_argument("--cols", type=int, default=None, help="每行几格（默认按数量自动定）")
    ap.add_argument("--kind", default=None, help="只看这一种物体（box、tool……）")
    ap.add_argument("--ckpt", default=None, help="给了就用这个 teacher 跑完整回合，存视频")
    ap.add_argument("--per_kind", type=int, default=3, help="视频：每种物体挑几个世界")
    ap.add_argument("--pick", default="all", choices=["all", "held", "best"], help="视频放哪些世界，见文件开头")
    ap.add_argument("--seconds", type=float, default=grasp_env.EPISODE_SECS)
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--size", type=int, default=260)
    ap.add_argument("--azimuth", type=float, default=215.0, help="镜头方位角：180 正对手心，越大越偏向拇指一侧")
    ap.add_argument("--elevation", type=float, default=-15.0, help="镜头俯仰角，越负越往下看")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda:0"
    nworld = 512  # 多建一些世界，好从里面挑出指定种类的物体
    if args.ckpt:
        _, env, policy = load_env_and_policy(args.ckpt, nworld, args.level, device)
    else:
        entry = env_registry.get(grasp_env.ENV_ID)
        cfg = entry.runner_cfg
        env = vecenv_wrapper.RslRlVecEnvWrapper(entry.env_builder(nworld=nworld, device=device),
                                                clip_actions=cfg.clip_actions, cfg=cfg.vecenv_wrapper_cfg)
        policy = None
    layer = env.unwrapped.device_layer
    sim = layer.sim
    obs, _ = env.reset()

    shape = layer.get_device("object_shape")
    ho = layer.get_device("handover")
    lib = object_library()
    idx = shape.asset_index.cpu().numpy()
    kinds = np.array([lib.kinds[i] for i in idx])
    if args.kind:
        worlds = np.flatnonzero(kinds == args.kind)[: args.n if policy is None else args.per_kind * len(KINDS)]
    elif policy is None:
        worlds = np.arange(args.n)
    else:  # 每种物体挑 per_kind 个，按种类轮流排
        per = [np.flatnonzero(kinds == k)[: args.per_kind] for k in KINDS]
        worlds = np.array([p[j] for j in range(args.per_kind) for p in per if j < len(p)])
    labels = []
    for w in worlds:
        i = idx[w]
        txt = f"{lib.kinds[i]} {lib.half_extents[i].max() * 2000:.0f}mm"
        labels.append(txt + (" pinch" if ho.pinch[w] > 0.5 else ""))

    model = sim.mj_model
    data = mujoco.MjData(model)
    r = mujoco.Renderer(model, args.size, args.size)
    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 0.32, args.azimuth, args.elevation

    if policy is None:
        tiles = []
        for w, lab in zip(worlds, labels):
            img = render_world(sim, nworld, int(w), model, data, r, cam)
            put_text(img, lab, (4, 16))
            tiles.append(img)
        out = args.out or "data/handover.png"
        cv2.imwrite(out, tile_grid(tiles, args.cols or 6))
        print(f"图：{out}（{len(worlds)} 个世界）")
        return

    # 每个世界的帧先压成 JPEG 存着（几十个世界 × 200 帧，原图太占内存），回合结束后再挑世界拼视频
    wt = torch.as_tensor(worlds, device=device)
    alive = np.ones(len(worlds), dtype=bool)
    dropped = np.zeros(len(worlds), dtype=bool)
    frames = [[] for _ in worlds]
    # 甩动阶段的握法：各手指（食指、中指、无名指、拇指）接触物体的步数，物体相对手的最大位移和转角
    contacts_dev = layer.get_device("contacts")
    obj_b, hand_b = model.body("object").id, model.site_bodyid[model.site("palm").id]
    touch = torch.zeros(len(worlds), 4, device=device)
    n_shake = torch.zeros(len(worlds), device=device)
    slip = torch.zeros(len(worlds), device=device)
    turn = torch.zeros(len(worlds), device=device)
    ref_p = torch.zeros(len(worlds), 3, device=device)
    ref_R = torch.eye(3, device=device).repeat(len(worlds), 1, 1)

    def obj_in_hand():
        Rh = grasp_env._quat_to_mat(sim.data.xquat[wt, hand_b].float())
        Ro = grasp_env._quat_to_mat(sim.data.xquat[wt, obj_b].float())
        d = (sim.data.xpos[wt, obj_b] - sim.data.xpos[wt, hand_b]).float()
        return torch.einsum("nji,nj->ni", Rh, d), Rh.transpose(1, 2) @ Ro

    with torch.inference_mode():
        for k in range(int(args.seconds / grasp_env.CONTROL_DT)):
            phase = ho._phase[wt, 0].long().cpu().numpy()
            obs, _, dones, extras = env.step(policy(obs))
            done = dones.bool()[wt].cpu().numpy()
            drop = done & ~extras["time_outs"].bool()[wt].cpu().numpy()
            dropped |= alive & drop
            alive &= ~done  # 结束的世界会自动重置成新回合，之后不再录，停在最后一帧
            shaking = torch.as_tensor(alive, device=device) & (ho._phase[wt, 0] >= 2)
            p_rel, R_rel = obj_in_hand()
            first = shaking & (n_shake == 0)
            ref_p = torch.where(first[:, None], p_rel, ref_p)
            ref_R = torch.where(first[:, None, None], R_rel, ref_R)
            cos = ((ref_R.transpose(1, 2) @ R_rel).diagonal(dim1=1, dim2=2).sum(-1) - 1) / 2
            slip = torch.where(shaking, torch.maximum(slip, (p_rel - ref_p).norm(dim=-1)), slip)
            turn = torch.where(shaking, torch.maximum(turn, torch.acos(cos.clamp(-1, 1))), turn)
            c = contacts_dev.get_measurements(sim)["contacts/found"][wt].reshape(len(worlds), -1) > 0
            per = torch.stack([c[:, a] | c[:, b] for a, b in (*FINGERS, THUMB)], 1)
            touch += per * shaking[:, None]
            n_shake += shaking.float()
            if k % 2:
                continue
            for j, w in enumerate(worlds):
                if not alive[j] and frames[j]:
                    frames[j].append(frames[j][-1])
                    continue
                img = render_world(sim, nworld, int(w), model, data, r, cam)
                put_text(img, labels[j], (4, 16))
                if dropped[j]:
                    put_text(img, "DROPPED", (4, args.size - 8), (80, 80, 255), 0.55)
                else:
                    put_text(img, PHASE_TEXT[phase[j]], (4, args.size - 8), (120, 255, 120))
                frames[j].append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1])
            if k % 50 == 0:
                print(f"  {k * grasp_env.CONTROL_DT:.0f}/{args.seconds:.0f} 秒")

    frac = (touch / n_shake.clamp(min=1)[:, None]).cpu().numpy()
    slip_mm, turn_deg = slip.cpu().numpy() * 1000, np.rad2deg(turn.cpu().numpy())
    held = ~dropped & (n_shake.cpu().numpy() > 0)
    on = frac >= 0.7
    pinch = (ho.pinch[wt] > 0.5).cpu().numpy()
    score = slip_mm + 0.2 * turn_deg
    contiguous = on[:, 0] & (on[:, 1] | ~on[:, 2])  # 食指在握；无名指在握时中指也要在握
    good = held & on[:, 3] & contiguous & ((on[:, :3].sum(1) >= 2) | pinch)
    good &= score <= 15
    print(f"没掉的世界 {held.sum()}/{len(worlds)}，其中握得像人的 {good.sum()}")
    pick = np.arange(len(worlds))
    if args.pick != "all":  # 按种类轮流挑，让每种物体都尽量出现
        ok = good if args.pick == "best" else held
        by_kind = []
        for k in KINDS:
            cand = sorted(pick[ok & (kinds[worlds] == k)], key=lambda j: score[j])
            assets = idx[worlds[cand]]
            by_kind.append([cand[i] for i in np.unique(assets, return_index=True)[1]])  # 同一个物体只放一次
            by_kind[-1].sort(key=lambda j: score[j])
        pick = np.array([b[j] for j in range(len(worlds)) for b in by_kind if j < len(b)])[: args.n]
    for j in pick:
        print(f"  {labels[j]:24s} 接触（食/中/无名/拇）{np.round(frac[j], 1)}  晃动 {slip_mm[j]:4.1f} mm {turn_deg[j]:4.1f}°")
    cols = args.cols or int(np.ceil(np.sqrt(len(pick))))
    out = args.out or "data/handover.mp4"
    writer = imageio.get_writer(out, fps=round(1 / (2 * grasp_env.CONTROL_DT)), quality=8)
    for t in range(len(frames[0])):
        tiles = [cv2.imdecode(frames[j][t], cv2.IMREAD_COLOR) for j in pick]
        writer.append_data(tile_grid(tiles, cols)[:, :, ::-1])
    writer.close()
    print(f"视频：{out}（{len(pick)} 个世界，{args.seconds:.0f} 秒）")


if __name__ == "__main__":
    main()
