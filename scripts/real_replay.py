"""把仿真里策略的舵机指令开环回放到真机上，粗看效果。

teacher 策略要用药瓶的位置、姿态、角速度，真机上没有，所以不能闭环跑。这里先在仿真里跑策略、
记下 8 个舵机指令，再按 50 Hz 原样发给真机。开环回放对药瓶初始位置很敏感，所以先在 CPU 上
用初始状态库检验每条候选轨迹，挑最稳的一条。

用法：
  uv run python scripts/real_replay.py sim runs/teacher_v1 [--candidates 8] [--seconds 9.8]
      生成 data/real/replay_traj.npz，打印每条轨迹开环回放的转动圈数
  uv run python scripts/real_replay.py real [--speed 1.0]
      真机：2 秒移到 HOME → 停 1 秒 → 回放 → 1 秒回到 HOME → 关扭矩
"""

import argparse
import dataclasses
import os
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from amazinghand import rotate_env

OUT = Path(__file__).resolve().parents[1] / "data" / "real"
TRAJ = OUT / "replay_traj.npz"


def yaw_turns(model: mujoco.MjModel, data: mujoco.MjData, ctrls: np.ndarray, qpos0: np.ndarray) -> float:
    """从 qpos0 出发开环施加 ctrls（每个控制步一行），返回药瓶绕竖直轴转过的圈数；掉了返回 nan。"""
    mujoco.mj_resetData(model, data)
    data.qpos[:] = qpos0
    data.ctrl[:] = rotate_env.HOME_MOTORS
    mujoco.mj_forward(model, data)
    body = model.body("object").id
    adr = model.joint("object").qposadr[0]
    nsub = round(rotate_env.CONTROL_DT / model.opt.timestep)
    total, prev = 0.0, None
    for c in ctrls:
        data.ctrl[:] = c
        for _ in range(nsub):
            mujoco.mj_step(model, data)
        x = data.xmat[body].reshape(3, 3)[:, 0]  # 瓶身 x 轴在水平面上的方向角
        yaw = np.arctan2(x[1], x[0])
        if prev is not None:
            total += (yaw - prev + np.pi) % (2 * np.pi) - np.pi
        prev = yaw
        if data.qpos[adr + 2] < 0.08:
            return float("nan")
    return total / (2 * np.pi)


def cmd_sim(args) -> None:
    import torch
    from mujoco_playground._src.rl import env_registry
    from mujoco_playground._src.rl.rsl_rl import checkpoint, vecenv_wrapper
    from rsl_rl import runners

    ckpt = Path(args.ckpt)
    if ckpt.is_dir():
        ckpt = Path(checkpoint.get_latest_checkpoint(ckpt))
    device = "cuda:0"
    entry = env_registry.get(rotate_env.ENV_ID)
    cfg = entry.runner_cfg
    cfg.nworld = args.candidates
    env = vecenv_wrapper.RslRlVecEnvWrapper(
        entry.env_builder(nworld=args.candidates, device=device),
        clip_actions=cfg.clip_actions, cfg=cfg.vecenv_wrapper_cfg)
    runner = runners.OnPolicyRunner(env, dataclasses.asdict(cfg), device=device)
    runner.load(str(ckpt), map_location=device)
    policy = runner.get_inference_policy(device=device)
    sim = env.unwrapped.device_layer.sim

    obs, _ = env.reset()
    steps = int(args.seconds / rotate_env.CONTROL_DT)
    ctrls = []
    with torch.inference_mode():
        for _ in range(steps):
            obs, _, dones, _ = env.step(policy(obs))
            ctrls.append(sim.data.ctrl.cpu().numpy().copy())
    ctrls = np.array(ctrls).transpose(1, 0, 2)  # (候选, 步, 8)

    model = mujoco.MjModel.from_xml_path(str(rotate_env.SCENE))
    data = mujoco.MjData(model)
    bank, _ = rotate_env.initial_states()
    print(f"每条候选轨迹从 {len(bank)} 个初始状态开环回放 {args.seconds} 秒（无域随机化）：")
    scores = []
    for i, c in enumerate(ctrls):
        t0 = time.time()
        turns = np.array([yaw_turns(model, data, c, q) for q in bank])
        held = ~np.isnan(turns)
        med = np.median(turns[held]) if held.any() else 0.0
        frac = np.mean(turns[held] > 0.5) * held.mean() if held.any() else 0.0
        scores.append(frac)
        print(f"  轨迹 {i}: 没掉 {held.mean():.0%}，转过 >0.5 圈的比例 {frac:.0%}，圈数中位数 {med:.2f}"
              f"（{time.time() - t0:.0f} 秒）")
    best = int(np.argmax(scores))
    c = ctrls[best]
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(TRAJ, ctrl=c, ckpt=str(ckpt), dt=rotate_env.CONTROL_DT)
    step = np.abs(np.diff(c, axis=0)).max() / rotate_env.CONTROL_DT
    print(f"选轨迹 {best}，存到 {TRAJ}")
    print(f"指令范围(°) {np.rad2deg(c.min()):.0f} ~ {np.rad2deg(c.max()):.0f}，单个舵机最大指令速度 {step:.1f} rad/s")


def cmd_real(args) -> None:
    from amazinghand.real_hand import RealHand, SafetyStop

    traj = np.load(TRAJ)
    ctrl = traj["ctrl"]
    rate = args.speed / float(traj["dt"])
    home = rotate_env.HOME_MOTORS
    OUT.mkdir(parents=True, exist_ok=True)
    with RealHand() as hand:
        hand.enable_holding()
        try:
            hand.move_to(home, 2.0)
            hand.track(np.tile(home, (50, 1)), 50.0)
            print(f"回放 {len(ctrl) / rate:.1f} 秒")
            log = hand.track(ctrl, rate, max_track_err=np.deg2rad(60))
            hand.move_to(home, 1.0)
        except SafetyStop as e:
            print(f"安全停止：{e}")
            return
    name = OUT / f"replay_{time.strftime('%Y%m%d-%H%M%S')}.npz"
    np.savez(name, **log)
    err = np.rad2deg(np.abs(log["q"] - log["cmd"]))
    print(f"日志：{name}")
    print(f"跟踪误差(°) 均值 {err.mean():.1f}，最大 {err.max():.1f}；"
          f"负载绝对值最大 {np.nanmax(np.abs(log['load'])):.0f}；实际频率 {len(ctrl) / log['t_cmd'][-1]:.1f} Hz")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sim")
    s.add_argument("ckpt")
    s.add_argument("--candidates", type=int, default=8)
    s.add_argument("--seconds", type=float, default=9.8)
    r = sub.add_parser("real")
    r.add_argument("--speed", type=float, default=1.0, help="回放速度倍数，<1 放慢")
    args = ap.parse_args()
    cmd_sim(args) if args.cmd == "sim" else cmd_real(args)


if __name__ == "__main__":
    main()
