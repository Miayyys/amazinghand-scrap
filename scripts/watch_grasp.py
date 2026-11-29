"""在 MuJoCo 窗口里实时看抓取策略（Playground 自带的 play.py 查看器和 MuJoCo 4.0.1 不兼容）。

用法：uv run python scripts/watch_grasp.py runs/grasp_teacher_v3 [--level 0.2] [--world 0]
检查点可以是文件或目录（取最新的）。窗口显示第 --world 个世界，回合结束后自动开始下一回合。
每个世界的物体在启动时分配好就不变了，每回合只换朝向、位置和搬运轨迹；
想看别的物体就换 --world。终端里打印每个回合的物体、搬运强度和结果。按 Ctrl+C 或关窗口退出。
"""

import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from eval_grasp import RENDER_FIELDS, load_env_and_policy

from amazinghand import grasp_env
from amazinghand.grasp_objects import object_library

PHASES = ("人还拿着", "已松手", "搬运中")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--level", type=float, default=0.2)
    ap.add_argument("--world", type=int, default=0)
    ap.add_argument("--nworld", type=int, default=16)
    ap.add_argument("--speed", type=float, default=1.0, help="播放速度，1 是实时")
    args = ap.parse_args()

    ckpt, env, policy = load_env_and_policy(args.ckpt, args.nworld, args.level)
    reaf = env.unwrapped
    layer = reaf.device_layer
    sim = layer.sim
    shape, ho = layer.get_device("object_shape"), layer.get_device("handover")
    lib = object_library()
    w, n = args.world, args.nworld
    model = sim.mj_model
    data = mujoco.MjData(model)
    print(f"检查点 {ckpt}，搬运等级 {args.level}，显示第 {w} 个世界")

    def describe():
        i = int(shape.asset_index[w])
        tilt = np.rad2deg(float(ho.max_angle[w]))
        return (f"{lib.kinds[i]}，{lib.masses[i] * 1000:.0f} g，最长边 {lib.half_extents[i].max() * 2000:.0f} mm，"
                f"搬运强度 {float(ho.severity[w]):.2f}（最大转角 {tilt:.0f}°）")

    obs, _ = env.reset()
    print("回合 1：" + describe())
    episode, t0 = 1, time.time()
    with mujoco.viewer.launch_passive(model, data) as viewer, torch.inference_mode():
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.5, 150.0, -15.0
        while viewer.is_running():
            phase = int(ho._phase[w, 0])
            obs, _, dones, extras = env.step(policy(obs))
            if bool(dones[w]):
                dropped = not bool(extras["time_outs"][w])
                print(f"  → {'掉了（' + PHASES[phase] + '）' if dropped else '撑满 6 秒'}")
                episode += 1
                print(f"回合 {episode}：" + describe())
            for f in RENDER_FIELDS:
                arr = getattr(sim.model, f)
                getattr(model, f)[:] = (arr[w] if arr.shape[0] == n else arr[0]).cpu().numpy().reshape(
                    getattr(model, f).shape)
            data.qpos[:] = sim.data.qpos[w].cpu().numpy()
            data.mocap_pos[:] = sim.data.mocap_pos[w].cpu().numpy()
            data.mocap_quat[:] = sim.data.mocap_quat[w].cpu().numpy()
            mujoco.mj_forward(model, data)
            viewer.cam.lookat[:] = data.site("palm").xpos  # 镜头跟着手心；距离和角度可以用鼠标调
            viewer.sync()
            t0 += grasp_env.CONTROL_DT / args.speed
            time.sleep(max(0.0, t0 - time.time()))


if __name__ == "__main__":
    main()
