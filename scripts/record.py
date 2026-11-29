"""无窗口回放策略：录一段 mp4，并统计药瓶转速和动作平滑度。

用法：uv run python scripts/record.py runs/teacher_v1 [--seconds 10] [--nworld 64] [--out video.mp4]
检查点可以是文件或目录（取最新的）。视频录的是第 0 个环境；统计用所有环境。
"""

import argparse
import dataclasses
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import mujoco
import numpy as np
import torch
from mujoco_playground._src.rl import env_registry
from mujoco_playground._src.rl.rsl_rl import checkpoint, vecenv_wrapper
from rsl_rl import runners

from amazinghand import rotate_env, rotate_mdp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--seconds", type=float, default=10.0)
    ap.add_argument("--nworld", type=int, default=64)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    ckpt = Path(args.ckpt)
    if ckpt.is_dir():
        ckpt = Path(checkpoint.get_latest_checkpoint(ckpt))
    out = Path(args.out) if args.out else ckpt.with_suffix(".mp4")
    device = "cuda:0"

    entry = env_registry.get(rotate_env.ENV_ID)
    cfg = entry.runner_cfg
    cfg.nworld = args.nworld
    env = vecenv_wrapper.RslRlVecEnvWrapper(
        entry.env_builder(nworld=args.nworld, device=device),
        clip_actions=cfg.clip_actions, cfg=cfg.vecenv_wrapper_cfg)
    runner = runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device=device)
    runner.load(str(ckpt), map_location=device)
    policy = runner.get_inference_policy(device=device)

    reaf_env = env.unwrapped
    sim = reaf_env.device_layer.sim
    model = mujoco.MjModel.from_xml_path(str(rotate_env.SCENE))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.08, 0.0, 0.12]
    cam.distance, cam.azimuth, cam.elevation = 0.38, 150.0, -40.0

    obs, _ = env.reset()
    steps = int(args.seconds / rotate_env.CONTROL_DT)
    frames, angvel, act, done_count = [], [], [], 0
    with torch.inference_mode():
        for _ in range(steps):
            a = policy(obs)
            obs, _, dones, _ = env.step(a)
            done_count += int(dones.sum())
            feats = {"object/xquat": sim.data.xquat[:, model.body("object").id],
                     "object/joint_vel": sim.data.qvel[:, model.joint("object").dofadr[0]:][:, :6]}
            angvel.append(rotate_mdp.object_angvel_world(feats)[:, 2].cpu().numpy())
            act.append(a.cpu().numpy())
            data.qpos[:] = sim.data.qpos[0].cpu().numpy()
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, cam)
            frames.append(renderer.render())

    imageio.mimsave(out, frames, fps=int(1 / rotate_env.CONTROL_DT))
    angvel, act = np.array(angvel), np.array(act)
    turns = angvel.sum(0) * rotate_env.CONTROL_DT / (2 * np.pi)
    print(f"视频：{out}")
    print(f"{args.nworld} 个环境 × {args.seconds:.0f} 秒：结束（掉落或超时）{done_count} 次")
    print(f"绕竖直轴角速度 均值 {angvel.mean():.2f} rad/s，中位数 {np.median(angvel):.2f}；"
          f"每个环境转的圈数 中位数 {np.median(turns):.2f}，最少 {turns.min():.2f}")
    clipped = np.clip(act, -1, 1)  # 环境里 DeltaActions 会把动作截到 ±1
    print(f"动作（截到 ±1 后）|a| 均值 {np.abs(clipped).mean():.2f}，相邻步变化 |Δa| 均值 "
          f"{np.abs(np.diff(clipped, axis=0)).mean():.2f}；网络原始输出 |a| 均值 {np.abs(act).mean():.2f}，"
          f"{(np.abs(act) > 1).mean():.0%} 的输出超出 ±1")


if __name__ == "__main__":
    main()
