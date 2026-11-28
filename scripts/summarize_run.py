"""从 TensorBoard 事件文件里打印一次训练的关键指标走势。

用法：uv run python scripts/summarize_run.py runs/teacher_v0 [--points 8]
"""

import argparse

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = [
    "Train/mean_reward",
    "Train/mean_episode_length",
    "Metrics/angvel_z",
    "Metrics/tilt_deg",
    "reward_episode/weighted/rotate",
    "reward_episode/weighted/dropped",
    "reward_episode/weighted/object_offset",
    "reward_episode/weighted/torque",
    "Policy/mean_noise_std",
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--points", type=int, default=8)
    args = ap.parse_args()

    acc = EventAccumulator(args.run, size_guidance={"scalars": 0})
    acc.Reload()
    available = acc.Tags()["scalars"]
    tags = [t for t in TAGS if t in available]
    missing = [t for t in TAGS if t not in available]
    if not tags:
        print("没有找到指标，现有的：", available)
        return
    steps = [e.step for e in acc.Scalars(tags[0])]
    print(f"{args.run}：已到第 {steps[-1]} 次迭代")
    idx = sorted({round(i * (len(steps) - 1) / (args.points - 1)) for i in range(args.points)})
    print(f"{'指标':40s}" + "".join(f"{steps[i]:>9d}" for i in idx))
    for t in tags:
        vals = acc.Scalars(t)
        print(f"{t:40s}" + "".join(f"{vals[i].value:9.3f}" for i in idx if i < len(vals)))
    if missing:
        print("（没有记录的指标：", ", ".join(missing), "）")


if __name__ == "__main__":
    main()
