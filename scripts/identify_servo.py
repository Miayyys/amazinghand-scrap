"""用真机激励日志辨识舵机参数，打印各延迟下的训练/验证误差和参数。

用法：uv run python scripts/identify_servo.py [日志.npz] [--delays 0.02 0.03] [--val multisine]
默认用 data/sysid/ 下最新的日志；--val 指定的段不参与拟合，只用来验证。
结果需要手动写回 models/amazinghand/robot.xml 的 scs0009 / mjcf 默认类。
"""

import argparse
import glob
import time

from amazinghand import sysid as S

# 当前 robot.xml 里的值（2026-11-28 辨识），作为优化起点。
CURRENT = dict(kp=2.06, kv=0.0473, forcerange=0.0974, damping=0.00926, armature=0.000281,
               frictionloss=0.0174, passive_armature=1e-7, passive_frictionloss=0.0379)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("log", nargs="?", default=None)
    ap.add_argument("--delays", type=float, nargs="+", default=[0.02, 0.03])
    ap.add_argument("--val", default="multisine")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()

    path = args.log or sorted(glob.glob(str(S.ROOT / "data" / "sysid" / "*.npz")))[-1]
    segs = S.load_segments(path)
    train = [s for s in segs if s.name != args.val]
    val = [s for s in segs if s.name == args.val]
    print(f"{path}: 训练段 {[s.name for s in train]}，验证段 {[s.name for s in val]}")

    spec = S.base_spec()
    for delay in args.delays:
        t = time.time()
        p, _, seqs = S.identify(train, delay, init=CURRENT, max_iters=args.iters)
        msg = f"delay {delay * 1000:.0f} ms: 训练 {S.rmse_deg(p, seqs):.2f}°"
        if val:
            msg += f"，验证 {S.rmse_deg(p, S.to_model_sequences(val, spec, delay)):.2f}°"
        print(f"{msg}（{time.time() - t:.0f} s）")
        print("   " + "  ".join(f"{k}={float(v.value[0]):.4g}" for k, v in p.items()))


if __name__ == "__main__":
    main()
