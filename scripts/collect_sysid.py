"""在真机上执行系统辨识激励轨迹并保存日志。

用法：uv run python scripts/collect_sysid.py [--rate 50] [--seed 0]
输出：data/sysid/<时间>.npz
"""

import argparse
import time
from pathlib import Path

import numpy as np

from amazinghand import excitation
from amazinghand.real_hand import MIDDLE_POS_DEG_BY_ID, OPEN_POSE, SERVO_IDS, RealHand, SafetyStop

OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "sysid"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=50.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--port", default="/dev/ttyACM0")
    args = ap.parse_args()

    cmds, segments = excitation.build(args.rate, args.seed)
    print(f"激励轨迹 {len(cmds)} 步，{len(cmds) / args.rate:.0f} 秒：", [s[0] for s in segments])

    with RealHand(args.port) as hand:
        hand.enable_holding()
        try:
            hand.move_to(cmds[0], duration=3.0)
            time.sleep(1.0)
            print("开始激励", flush=True)
            log = hand.track(
                cmds,
                rate_hz=args.rate,
                max_load=900.0,
                max_load_time=0.5,
                max_track_err=np.deg2rad(100),
            )
            print("激励完成，回到张开姿态", flush=True)
            hand.move_to(OPEN_POSE, duration=2.0)
        except SafetyStop as e:
            print("安全停止：", e)
            return

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}.npz"
    np.savez(
        out,
        rate_hz=args.rate,
        seed=args.seed,
        servo_ids=np.array(SERVO_IDS),
        middle_pos_deg_by_id=MIDDLE_POS_DEG_BY_ID,
        segment_names=np.array([s[0] for s in segments]),
        segment_bounds=np.array([[s[1], s[2]] for s in segments]),
        **log,
    )
    dt = np.diff(log["t_cmd"])
    err = np.rad2deg(np.abs(log["q"] - log["cmd"]))
    print(f"已保存 {out}")
    print(f"控制周期 {dt.mean() * 1000:.2f} ± {dt.std() * 1000:.2f} ms（最大 {dt.max() * 1000:.1f}）")
    print(f"读位置耗时 {np.mean(log['t_read'][:, 1] - log['t_read'][:, 0]) * 1000:.2f} ms")
    print(f"跟踪误差 中位数 {np.median(err):.1f}°，95% 分位 {np.percentile(err, 95):.1f}°")
    print(f"最大负载 {np.nanmax(np.abs(log['load']), axis=0)}")


if __name__ == "__main__":
    main()
