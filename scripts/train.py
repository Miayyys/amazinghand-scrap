"""训练策略（Playground 的 rsl-rl 训练入口，先注册 AmazingHandGrasp 和 AmazingHandRotate）。

默认训练递物抓取（AmazingHandGrasp）；训练转动用 --env=AmazingHandRotate。

用法：uv run python scripts/train.py [--logdir runs/xxx] [--overrides '{"max_iterations": 100, "nworld": 1024}']
其余参数和 `playground train rsl_rl` 相同。默认日志目录是 runs/<时间>。
用 TensorBoard 看曲线：uv run tensorboard --logdir runs

中断后恢复：每 save_interval（默认 50）次迭代存一个 model_<迭代数>.pt。
  uv run python scripts/train.py --resume_path runs/xxx --logdir runs/xxx_resume \
      --overrides '{"max_iterations": <剩余次数>}'
--resume_path 可以是检查点文件，也可以是目录（自动取最新的）。会恢复策略、优化器和迭代计数，
critic 会重新初始化（Playground 的设计）；max_iterations 是"再跑多少次"。
"""

import sys
import time
from pathlib import Path

from absl import app
from mujoco_playground.rl.rsl_rl import train

from amazinghand import grasp_env, rotate_env  # noqa: F401  导入即注册两个环境

if __name__ == "__main__":
    if not any(a.startswith("--env") for a in sys.argv[1:]):
        sys.argv.append(f"--env={grasp_env.ENV_ID}")
    for i, a in enumerate(sys.argv):
        if a.startswith("--resume_path"):
            key, _, path = a.partition("=")
            if not path and i + 1 < len(sys.argv):
                path, sys.argv[i + 1] = sys.argv[i + 1], ""
            p = Path(path)
            if p.is_dir():
                ckpts = sorted(p.glob("model_*.pt"), key=lambda f: int(f.stem.split("_")[1]))
                if not ckpts:
                    sys.exit(f"{p} 里没有 model_*.pt 检查点")
                p = ckpts[-1]
                print(f"从 {p} 恢复")
            sys.argv[i] = f"--resume_path={p}"
    sys.argv = [a for a in sys.argv if a != ""]
    if not any(a.startswith("--logdir") for a in sys.argv[1:]):
        runs = Path(__file__).resolve().parents[1] / "runs"
        sys.argv.append(f"--logdir={runs / time.strftime('%Y%m%d-%H%M%S')}")
    app.run(train.main)
