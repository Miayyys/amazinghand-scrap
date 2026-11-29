# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目目标

研究 AmazingHand 灵巧手：强化学习（RL）控制，以及 sim2real（从仿真迁移到真机）。

当前目标是递物抓取：用摄像头和关节角，握住人递过来的各种物体，甩动也不掉。目标、分阶段路线和本机条件见 `docs/roadmap.md`，路线有变化时同步更新那份文件。

## 环境

用 `uv` 管理，Python 固定为 3.12（`.python-version`）。依赖写在 `pyproject.toml`，版本锁在 `uv.lock`。

- 同步环境：`uv sync`
- 运行脚本：`uv run python <script.py>`
- 添加依赖：`uv add <pkg>`，不要用 pip 直接往 `.venv` 里装。

PyTorch 用 pip 包自带的 CUDA 库，不用系统的 `/opt/cuda`。软件栈和原因见 `docs/roadmap.md`。

## 代码结构

- `models/amazinghand/`：MuJoCo 模型。上游原样导入后再修改，改动记在该目录的 `README.md` 和 git 历史里。
- `src/amazinghand/`：Python 包（`uv sync` 会以可编辑方式安装）。`real_hand.py` 是真机底层控制。

## 真机

- 右手，8 个 SCS0009 舵机，串口 `/dev/ttyACM0`，1 Mbps。正对手掌从右往左，舵机 1/2 是拇指、3/4 食指、5/6 中指、7/8 无名指，奇数号是 motor1。仿真里 `finger1`–`finger4` 依次是食指、中指、无名指、拇指；`real_hand.py` 的对外接口按仿真顺序排列，用 `SERVO_IDS` 映射到舵机 ID。
- 对外接口一律用相对中位的弧度，零点和方向与仿真的 motor 关节一致。中位标定在 `real_hand.py` 的 `MIDDLE_POS_DEG`。
- SCS0009 不支持 sync read，只能逐个读；sync write 可以用。
- 使能扭矩前必须先把目标位置写成当前位置（`RealHand.enable_holding`），否则舵机会全速冲向寄存器里的旧目标。
- 摄像头：`/dev/video2`（USB 2.0 Camera，MJPG 最高 1080p 30 帧），在手的正前方。`/dev/video0` 是笔记本自带摄像头。
- 让真机动之前先告诉用户要做什么。

## 代码版本规范

- 代码版本只用 git 提交和分支管理。要尝试新思路或做实验，就开新分支，不要复制文件。
- 同一功能的代码只保留一份。不要创建 `xxx_v1.py`、`xxx_v2.py`、`xxx_new.py`、`xxx_old.py`、`xxx_backup.py` 这类并存版本，也不要整段注释掉旧实现留作备份。改动直接在原文件上做，需要旧版本时从 git 历史里找回。
- 如果确实需要多个变体同时可选（比如几种奖励函数、几种策略结构），用配置项或参数切换，放在同一套代码里，不要拆成多份平行文件。
