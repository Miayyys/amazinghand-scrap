"""训练手内转动策略（Playground 的 rsl-rl 训练入口，先注册 AmazingHandRotate）。

用法：uv run python scripts/train.py [--logdir runs/xxx] [--overrides '{"max_iterations": 100, "nworld": 1024}']
其余参数和 `playground train rsl_rl` 相同。默认日志目录是 runs/<时间>。
用 TensorBoard 看曲线：uv run tensorboard --logdir runs
"""

import sys
import time
from pathlib import Path

from absl import app
from mujoco_playground.rl.rsl_rl import train

from amazinghand import rotate_env

if __name__ == "__main__":
    if not any(a.startswith("--env") for a in sys.argv[1:]):
        sys.argv.append(f"--env={rotate_env.ENV_ID}")
    if not any(a.startswith("--logdir") for a in sys.argv[1:]):
        runs = Path(__file__).resolve().parents[1] / "runs"
        sys.argv.append(f"--logdir={runs / time.strftime('%Y%m%d-%H%M%S')}")
    app.run(train.main)
