"""Student 策略：看两通道分割图（手、物体）+ 本体感知，模仿 teacher（DAgger，scripts/train_student.py）。

图像流程（仿真和真机共用 `crop_masks`，这样两边裁出来的画面一致）：
1. 拿到整幅画面里手和物体的二值分割图。真机上用 SAM 2 之类的分割模型，仿真里用 GPU 光线追踪
   （MuJoCo Warp）渲染每个世界的分割图。
2. `crop_masks`：以手的分割区域的重心为中心，按手的面积开方定裁剪框大小（离摄像头远近都裁出差不多的
   画面），缩小到 IMG×IMG。手不在画面里时整幅图为 0。

仿真摄像头（`StudentCamera`）：每个世界每回合随机一个摆在手前方的位置（左右 ±35°、俯仰 -5°–40°、
距离 0.25–0.7 m），固定在世界里（真机摄像头放在桌上）。为了省像素，渲染时让镜头转向手、视场角只框住手
附近，相当于真机从大画面里裁一块；手偏离初始视线超过真机视场的一半时当作出画（整幅图为 0）。
"""

from __future__ import annotations

import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import torch
import warp as wp
from torch import nn
from torch.nn import functional as F

IMG = 64  # 策略看到的分割图边长
RENDER = 112  # 仿真渲染分辨率（裁剪前）
VIEW_HALF = 0.2  # 渲染时视场框住手周围的半高（米），要能装下整个底座和伸直的手指
CROP_K = 1.25  # 裁剪框半边长 = CROP_K * sqrt(手的像素面积)
MIN_HAND_FRAC = 0.002  # 手的面积小于整幅图的这个比例就当作没看到
N_PROPRIO = 64  # teacher policy 观测的前 64 维：舵机角 [t-3..t] 和网络原始输出 [t-4..t-1]，各 4 帧（旧到新）


def crop_masks(hand: torch.Tensor, obj: torch.Tensor, out: int = IMG, k: float = CROP_K):
    """以手为中心裁剪并缩放分割图。

    hand, obj: (n, H, W) 的 0/1 图（bool 或 float）。返回 (n, 2, out, out) 的 float 图和 (n,) 的 valid
    （手在画面里）。真机上把一帧的 SAM 结果加一维 batch 传进来即可。
    """
    n, h, w = hand.shape
    hand, obj = hand.float(), obj.float()
    area = hand.sum((1, 2))
    valid = area > MIN_HAND_FRAC * h * w
    ys = torch.arange(h, device=hand.device, dtype=hand.dtype)
    xs = torch.arange(w, device=hand.device, dtype=hand.dtype)
    a = area.clamp(min=1.0)
    cy = (hand.sum(2) * ys).sum(1) / a
    cx = (hand.sum(1) * xs).sum(1) / a
    half = k * a.sqrt()
    # affine_grid 的坐标是 [-1, 1]（align_corners=False 时像素中心在 (2i+1)/W-1）
    theta = torch.zeros(n, 2, 3, device=hand.device, dtype=hand.dtype)
    theta[:, 0, 0] = half * 2 / w
    theta[:, 1, 1] = half * 2 / h
    theta[:, 0, 2] = (2 * cx + 1) / w - 1
    theta[:, 1, 2] = (2 * cy + 1) / h - 1
    grid = F.affine_grid(theta, (n, 2, out, out), align_corners=False)
    img = F.grid_sample(torch.stack([hand, obj], 1), grid, mode="bilinear", padding_mode="zeros",
                        align_corners=False)
    return img * valid[:, None, None, None], valid


def augment_masks(img: torch.Tensor, valid: torch.Tensor, gen: torch.Generator | None = None):
    """模拟分割模型的误差：边缘胀缩一两个像素、物体被人手挡住一块、偶尔整幅分割失败。"""
    n = img.shape[0]
    dev = img.device

    def rand(*shape):
        return torch.rand(*shape, device=dev, generator=gen)

    # 每个通道独立：30% 胀一圈，30% 缩一圈
    dil = F.max_pool2d(img, 3, 1, 1)
    ero = -F.max_pool2d(-img, 3, 1, 1)
    r = rand(n, 2, 1, 1)
    img = torch.where(r < 0.3, dil, torch.where(r < 0.6, ero, img))
    # 25% 的帧物体被挡住一块矩形（人手递东西时挡住一部分）
    ys = torch.arange(IMG, device=dev).view(1, IMG, 1)
    xs = torch.arange(IMG, device=dev).view(1, 1, IMG)
    c = rand(n, 2) * IMG
    s = (0.15 + 0.35 * rand(n, 2)) * IMG / 2
    box = ((ys - c[:, 0, None, None]).abs() < s[:, 0, None, None]) & (
        (xs - c[:, 1, None, None]).abs() < s[:, 1, None, None])
    occlude = (rand(n) < 0.25)[:, None, None] & box
    img = torch.cat([img[:, :1], img[:, 1:] * ~occlude[:, None]], 1)
    # 3% 的帧整幅分割失败
    fail = rand(n) < 0.03
    img = img * ~fail[:, None, None, None]
    return img, valid & ~fail


def _look_at(pos: torch.Tensor, target: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    """MuJoCo 摄像头的 xmat（列是摄像头的 x 右、y 上、z 朝后），镜头看向 target。"""
    f = F.normalize(target - pos, dim=-1)
    up = torch.tensor([0.0, 0.0, 1.0], device=pos.device).expand_as(f)
    x = F.normalize(torch.linalg.cross(f, up), dim=-1)
    z = -f
    y = torch.linalg.cross(z, x)
    c, s = torch.cos(roll)[:, None], torch.sin(roll)[:, None]
    x, y = c * x + s * y, -s * x + c * y
    return torch.stack([x, y, z], dim=-1)


class StudentCamera:
    """在 GPU 上给每个世界渲染一个随机摆放的摄像头的分割图，并裁成 student 的输入。"""

    def __init__(self, sim, *, azimuth=(-35.0, 35.0), elevation=(-5.0, 40.0), distance=(0.25, 0.7),
                 aim_jitter=0.02, roll=5.0, real_half_fov=(25.0, 35.0), delay_steps=(1, 4),
                 seed: int = 0):
        self.sim = sim
        mjm: mujoco.MjModel = sim.mj_model
        self.m, self.d = sim.warp_model, sim.warp_data
        self.n = self.d.nworld
        self.dev = sim.xpu_device
        self.cam = mjm.camera("student").id
        self.palm_site = mjm.site("palm").id
        self.rc = mjw.create_render_context(
            mjm, nworld=self.n, cam_res=(RENDER, RENDER), render_rgb=False, render_depth=False,
            render_seg=True, cam_active=["student"], use_precomputed_rays=False, use_textures=False,
            enabled_geom_groups=[0, 2], use_ambient_lighting=False, enable_specular=False,
            enable_emission=False, enable_per_light_ambient=False)
        # 视场角按世界设：把 (1, ncam) 的 cam_fovy 换成 (nworld, ncam)
        fovy = np.repeat(mjm.cam_fovy[None].astype(np.float32), self.n, 0)
        self.m.cam_fovy = wp.array(fovy, dtype=float, device=str(self.dev))
        self.fovy = wp.to_torch(self.m.cam_fovy)
        self.cam_xpos = wp.to_torch(self.d.cam_xpos)
        self.cam_xmat = wp.to_torch(self.d.cam_xmat)
        self.site_xpos = wp.to_torch(self.d.site_xpos)
        self.seg_out = wp.zeros((self.n, RENDER, RENDER), dtype=wp.vec2i, device=str(self.dev))
        self.seg = wp.to_torch(self.seg_out)
        # geom id -> 类别（0 背景，1 手，2 物体）
        hand_root = mjm.body("hand_mount").id
        obj_body = mjm.body("object").id
        cls = np.zeros(mjm.ngeom + 1, dtype=np.int64)  # 最后一格给背景（id -1）
        for g in range(mjm.ngeom):
            b = mjm.geom_bodyid[g]
            if mjm.body_rootid[b] == hand_root and mjm.geom_group[g] == 2:
                cls[g] = 1
            elif b == obj_body:
                cls[g] = 2
        self.geom_cls = torch.from_numpy(cls).to(self.dev)

        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        self.ranges = dict(azimuth=azimuth, elevation=elevation, distance=distance, roll=roll,
                           real_half_fov=real_half_fov)
        self.aim_jitter = aim_jitter
        self.delay_steps = delay_steps
        n, dev = self.n, self.dev
        self.pos = torch.zeros(n, 3, device=dev)
        self.aim_offset = torch.zeros(n, 3, device=dev)
        self.roll = torch.zeros(n, device=dev)
        self.dir0 = torch.zeros(n, 3, device=dev)
        self.half_fov = torch.zeros(n, device=dev)
        self.delay = torch.zeros(n, dtype=torch.long, device=dev)
        self.buf_len = delay_steps[1] + 1
        self.buf = torch.zeros(self.buf_len, n, 2, IMG, IMG, device=dev)
        self.buf_valid = torch.zeros(self.buf_len, n, dtype=torch.bool, device=dev)
        self.head = 0
        self.augment = True

    def _u(self, lo, hi, n):
        return lo + (hi - lo) * torch.rand(n, device=self.dev, generator=self.gen)

    def palm(self) -> torch.Tensor:
        return self.site_xpos[:, self.palm_site]

    def reset(self, env_mask: torch.Tensor) -> None:
        """给 env_mask 里的世界重新随机摄像头（在回合开始、手还在初始位置时调用）。"""
        idx = env_mask.nonzero().squeeze(1)
        if idx.numel() == 0:
            return
        k, r = idx.numel(), self.ranges
        az = torch.deg2rad(self._u(*r["azimuth"], k))
        el = torch.deg2rad(self._u(*r["elevation"], k))
        dist = self._u(*r["distance"], k)
        offset = (torch.rand(k, 3, device=self.dev, generator=self.gen) * 2 - 1) * self.aim_jitter
        target = self.palm()[idx] + offset
        d = torch.stack([torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)], -1)
        self.pos[idx] = target + dist[:, None] * d
        self.aim_offset[idx] = offset
        self.roll[idx] = torch.deg2rad(self._u(-r["roll"], r["roll"], k))
        self.dir0[idx] = -d
        self.half_fov[idx] = torch.deg2rad(self._u(*r["real_half_fov"], k))
        lo, hi = self.delay_steps
        self.delay[idx] = torch.randint(lo, hi + 1, (k,), device=self.dev, generator=self.gen)
        self.buf[:, idx] = 0.0
        self.buf_valid[:, idx] = False

    def render(self) -> tuple[torch.Tensor, torch.Tensor]:
        """渲染当前帧，返回 (n, H, W) 的手、物体二值图和 (n,) 手在真机视场内。"""
        target = self.palm() + self.aim_offset
        rel = target - self.pos
        dist = rel.norm(dim=-1)
        in_fov = torch.acos((F.normalize(rel, dim=-1) * self.dir0).sum(-1).clamp(-1, 1)) < self.half_fov
        self.cam_xpos[:, self.cam] = self.pos
        self.cam_xmat[:, self.cam] = _look_at(self.pos, target, self.roll).reshape(self.n, 9).view_as(
            self.cam_xmat[:, self.cam])
        self.fovy[:, self.cam] = torch.rad2deg(2 * torch.atan(VIEW_HALF / dist))
        mjw.refit_bvh(self.m, self.d, self.rc)
        mjw.render(self.m, self.d, self.rc)
        mjw.get_segmentation(self.rc, 0, self.seg_out)
        cls = self.geom_cls[self.seg[..., 0].long()]  # id -1 取到最后一格（背景）
        return cls == 1, cls == 2, in_fov

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        """渲染、裁剪、加噪声，放进延迟缓冲区，返回每个世界延迟后的 (n, 2, IMG, IMG) 图和 valid。"""
        hand, obj, in_fov = self.render()
        img, valid = crop_masks(hand, obj)
        valid = valid & in_fov
        img = img * in_fov[:, None, None, None]
        if self.augment:
            img, valid = augment_masks(img, valid, self.gen)
        self.head = (self.head + 1) % self.buf_len
        self.buf[self.head] = img
        self.buf_valid[self.head] = valid
        slot = (self.head - self.delay) % self.buf_len
        ar = torch.arange(self.n, device=self.dev)
        return self.buf[slot, ar], self.buf_valid[slot, ar]


class StudentPolicy(nn.Module):
    """CNN 编码分割图，和本体感知拼起来过 GRU，输出 8 维动作。"""

    def __init__(self, n_proprio: int = N_PROPRIO, n_act: int = 8, hidden: int = 256):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(2, 16, 5, 2, 2), nn.ELU(),
            nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ELU(),
            nn.Flatten(), nn.Linear(64 * (IMG // 16) ** 2, 128), nn.ELU(),
        )
        self.inp = nn.Sequential(nn.Linear(128 + n_proprio + 1, hidden), nn.ELU())
        self.gru = nn.GRU(hidden, hidden)
        self.head = nn.Sequential(nn.Linear(hidden, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                                  nn.Linear(128, n_act))
        self.register_buffer("proprio_mean", torch.zeros(n_proprio))
        self.register_buffer("proprio_std", torch.ones(n_proprio))
        self.hidden = hidden
        self.n_proprio = n_proprio

    def initial_state(self, n: int, device) -> torch.Tensor:
        return torch.zeros(1, n, self.hidden, device=device)

    def forward(self, img, valid, proprio, h, done=None):
        """img (T, n, 2, IMG, IMG)、valid (T, n)、proprio (T, n, P)、h (1, n, H)。
        done (T, n)：这一步之前回合结束了，GRU 状态清零。返回动作 (T, n, A) 和最后的状态。"""
        t, n = proprio.shape[:2]
        f = self.cnn(img.reshape(t * n, 2, IMG, IMG)).reshape(t, n, -1)
        p = (proprio - self.proprio_mean) / self.proprio_std
        x = self.inp(torch.cat([f, p, valid[..., None].float()], -1))
        outs = []
        for i in range(t):
            if done is not None:
                h = h * (~done[i]).float()[None, :, None]
            o, h = self.gru(x[i : i + 1], h)
            outs.append(o)
        return self.head(torch.cat(outs, 0)), h


class StudentAgent:
    """把摄像头、网络和 GRU 状态包成和 teacher 一样的 `policy(obs)` 接口，评估脚本用。

    每次 env.step 之后要调用 `reset(dones)`：结束的世界重新随机摄像头、清空 GRU 状态。
    image：对照实验用。"normal" 正常；"no_object" 物体通道清零；"blank" 整幅图清零、valid 为假。"""

    def __init__(self, sim, net: StudentPolicy, seed: int = 0, image: str = "normal"):
        assert image in ("normal", "no_object", "blank"), image
        self.image = image
        self.cam = StudentCamera(sim, seed=seed)
        self.net = net
        self.h = net.initial_state(self.cam.n, self.cam.dev)
        self.cam.reset(torch.ones(self.cam.n, dtype=torch.bool, device=self.cam.dev))

    def __call__(self, obs):
        img, valid = self.cam.step()
        if self.image == "no_object":
            img = torch.cat([img[:, :1], torch.zeros_like(img[:, 1:])], 1)
        elif self.image == "blank":
            img, valid = torch.zeros_like(img), torch.zeros_like(valid)
        a, self.h = self.net(img[None], valid[None], obs["policy"][None, :, :self.net.n_proprio], self.h)
        return a[0]

    def reset(self, dones: torch.Tensor) -> None:
        d = dones.bool()
        self.h = self.h * (~d).float()[None, :, None]
        self.cam.reset(d)


def load_student(path, device) -> StudentPolicy:
    """本体感知的维数按检查点来（student_v1 只用了前 48 维：漏掉了最近两帧动作）。"""
    state = torch.load(path, map_location=device)["student"]
    net = StudentPolicy(n_proprio=state["proprio_mean"].shape[0]).to(device)
    net.load_state_dict(state)
    net.eval()
    return net
