"""用 DAgger 训练看分割图的 student：student 自己控制手（开始一段时间混入 teacher 的动作），每一步都问
teacher 该怎么动，用 teacher 的动作当标签做回归。

用法：uv run python scripts/train_student.py runs/<teacher 目录或检查点> --logdir runs/student_v1 \
          [--nworld 1024] [--iters 1500] [--level 1.0]
每 50 次迭代存 student_<迭代数>.pt；日志里的掉落率是已结束回合里掉落的比例（β=0 之后就是 student 自己的成绩）。
评估：uv run python scripts/eval_grasp.py runs/student_v1 --student
"""

import argparse
import time
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.tensorboard import SummaryWriter

from eval_grasp import load_env_and_policy
from amazinghand.student import N_PROPRIO, StudentCamera, StudentPolicy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("teacher")
    ap.add_argument("--logdir", required=True)
    ap.add_argument("--nworld", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=24, help="每次迭代每个世界的步数（BPTT 长度）")
    ap.add_argument("--beta_iters", type=int, default=100, help="teacher 动作混入比例 β 从 1 线性降到 0 用的迭代数")
    ap.add_argument("--level", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--mini_batches", type=int, default=4, help="每次迭代按世界分几批更新（省显存）")
    ap.add_argument("--resume", default=None)
    args = ap.parse_args()

    device, n, T = "cuda:0", args.nworld, args.steps
    logdir = Path(args.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    ckpt, env, teacher = load_env_and_policy(args.teacher, n, args.level, device)
    print(f"teacher：{ckpt}")
    sim = env.unwrapped.device_layer.sim
    cam = StudentCamera(sim, seed=1)

    net = StudentPolicy().to(device)
    norm = torch.load(ckpt, map_location=device, weights_only=False)["actor_state_dict"]
    net.proprio_mean.copy_(norm["obs_normalizer._mean"][0, :N_PROPRIO])
    net.proprio_std.copy_(norm["obs_normalizer._std"][0, :N_PROPRIO].clamp(min=1e-2))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    start = 0
    if args.resume:
        state = torch.load(args.resume, map_location=device)
        net.load_state_dict(state["student"])
        opt.load_state_dict(state["opt"])
        start = state["iter"] + 1
    writer = SummaryWriter(logdir)

    obs, _ = env.reset()
    assert obs["policy"].shape[1] == 112, obs["policy"].shape
    cam.reset(torch.ones(n, dtype=torch.bool, device=device))
    h = net.initial_state(n, device)
    done_prev = torch.zeros(n, dtype=torch.bool, device=device)
    imgs = torch.zeros(T, n, 2, 64, 64, dtype=torch.float16, device=device)
    valids = torch.zeros(T, n, dtype=torch.bool, device=device)
    props = torch.zeros(T, n, N_PROPRIO, device=device)
    labels = torch.zeros(T, n, 8, device=device)
    dones = torch.zeros(T, n, dtype=torch.bool, device=device)
    t0 = time.time()
    n_done = n_drop = 0
    for it in range(start, args.iters):
        beta = max(0.0, 1.0 - it / args.beta_iters)
        h0 = h.detach()
        net.eval()
        with torch.no_grad():
            for t in range(T):
                img, valid = cam.step()
                prop = obs["policy"][:, :N_PROPRIO]
                a_teacher = teacher(obs)
                a_student, h = net(img[None], valid[None], prop[None], h, done_prev[None])
                imgs[t], valids[t], props[t], labels[t], dones[t] = img, valid, prop, a_teacher, done_prev
                use_teacher = torch.rand(n, device=device) < beta
                a = torch.where(use_teacher[:, None], a_teacher, a_student[0])
                obs, _, d, extras = env.step(a)
                done_prev = d.bool()
                cam.reset(done_prev)
                n_done += int(done_prev.sum())
                n_drop += int((done_prev & ~extras["time_outs"].bool()).sum())
        net.train()
        losses = []
        for idx in torch.randperm(n, device=device).chunk(args.mini_batches):
            pred, _ = net(imgs[:, idx].float(), valids[:, idx], props[:, idx], h0[:, idx], dones[:, idx])
            loss = F.mse_loss(pred, labels[:, idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        loss = torch.tensor(losses).mean()

        writer.add_scalar("loss", loss.item(), it)
        writer.add_scalar("beta", beta, it)
        if (it + 1) % 10 == 0:
            drop = n_drop / max(n_done, 1)
            writer.add_scalar("drop_rate", drop, it)
            el = time.time() - t0
            print(f"迭代 {it + 1}/{args.iters}  loss {loss.item():.4f}  β {beta:.2f}  "
                  f"结束回合 {n_done} 掉落率 {drop:.0%}  已用 {el / 60:.0f} 分钟", flush=True)
            n_done = n_drop = 0
        if (it + 1) % 50 == 0 or it + 1 == args.iters:
            torch.save({"student": net.state_dict(), "opt": opt.state_dict(), "iter": it,
                        "teacher": str(ckpt)}, logdir / f"student_{it + 1}.pt")


if __name__ == "__main__":
    main()
