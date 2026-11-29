"""在交互式查看器里回放策略（Playground 的 play 入口，先注册两个环境，默认 AmazingHandGrasp）。

用法：uv run python scripts/play.py --resume_path runs/teacher_v1
--resume_path 可以是检查点文件或目录（取最新的）；其余参数和 `playground play rsl_rl` 相同。
"""

import sys

from absl import app
from mujoco_playground.rl.rsl_rl import play

from amazinghand import grasp_env, rotate_env  # noqa: F401  导入即注册两个环境

if __name__ == "__main__":
    if not any(a.startswith("--env") for a in sys.argv[1:]):
        sys.argv.append(f"--env={grasp_env.ENV_ID}")
    app.run(play.main)
