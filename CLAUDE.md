# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目目标

研究 AmazingHand 灵巧手：强化学习（RL）控制，以及 sim2real（从仿真迁移到真机）。

当前目标是只用本体感知的手内转动物体。目标、分阶段路线和本机条件见 `docs/roadmap.md`，路线有变化时同步更新那份文件。

## 环境

用 `uv` 管理，Python 固定为 3.12（`.python-version`）。依赖写在 `pyproject.toml`，版本锁在 `uv.lock`。

- 同步环境：`uv sync`
- 运行脚本：`uv run python <script.py>`
- 添加依赖：`uv add <pkg>`，不要用 pip 直接往 `.venv` 里装。

PyTorch 用 pip 包自带的 CUDA 库，不用系统的 `/opt/cuda`。软件栈和原因见 `docs/roadmap.md`。

还没有代码。等有了代码和测试，再在这里补充测试命令和整体架构。

## 代码版本规范

- 代码版本只用 git 提交和分支管理。要尝试新思路或做实验，就开新分支，不要复制文件。
- 同一功能的代码只保留一份。不要创建 `xxx_v1.py`、`xxx_v2.py`、`xxx_new.py`、`xxx_old.py`、`xxx_backup.py` 这类并存版本，也不要整段注释掉旧实现留作备份。改动直接在原文件上做，需要旧版本时从 git 历史里找回。
- 如果确实需要多个变体同时可选（比如几种奖励函数、几种策略结构），用配置项或参数切换，放在同一套代码里，不要拆成多份平行文件。
