"""抓取任务的物体库：随机大小的基本形状和几种组合形状，交给 MultiAssetDevice 按世界分配。

大小和重量参照用户手边的物体：药瓶（Ø51×65 mm，约 20 g）、耳机仓、鼠标（约 100 g）、手柄（约 15 cm、
约 250 g）、玩偶、螺丝刀（tool：塑料握把加一根钢杆，重心偏在一头）。密度在 60–700 kg/m³ 之间按对数均匀取，质量限制在 8–280 g。
每种形状里有 SMALL_FRACTION 的物体整体缩小到 SMALL_SCALE 倍（最小 1 cm 多，像笔帽、小零件），
用来练拇指和食指对捏。

每个物体还记下人递过来时让对方抓的部位（握持部位）：中心、粗细，以及物体其余部分相对它的方向。
螺丝刀递的是握把，杆朝外；其余物体握持部位就是整个物体（中心在包围盒中心）。
"""

from __future__ import annotations

import dataclasses
import functools

import mujoco
import numpy as np
from reaf.simulation.torch import MultiAsset

KINDS = ("box", "cylinder", "sphere", "capsule", "ellipsoid", "gamepad", "dumbbell", "lshape", "tool")
MASS_RANGE = (0.008, 0.28)
N_POINTS = 384
DENSITY_RANGE = (60.0, 700.0)
STEEL_DENSITY = 7800.0
SMALL_FRACTION = 1 / 3
SMALL_SCALE = (0.25, 0.6)


@dataclasses.dataclass(frozen=True)
class ObjectLibrary:
    assets: tuple[MultiAsset, ...]
    kinds: tuple[str, ...]
    half_extents: np.ndarray  # (n, 3) 物体系里包围盒的半边长（包围盒以物体系原点为中心）
    masses: np.ndarray  # (n,)
    surface_points: np.ndarray  # (n, N_POINTS, 3) 物体系里的表面采样点，摆放物体时用来算真实的最近表面
    grip_center: np.ndarray  # (n, 3) 物体系里握持部位的中心
    grip_away: np.ndarray  # (n, 3) 物体其余部分相对握持部位的方向（单位向量；握持部位就是整个物体时为 0）
    grip_size: np.ndarray  # (n,) 握持部位要捏住的粗细（米），用来判断能不能两指捏


def _add(body, kind: str, **kw):
    t = {
        "box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
        "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    }[kind]
    # condim 4：滑动摩擦 + 防转摩擦。两种摩擦系数都由环境的域随机化设置
    g = body.add_geom(type=t, contype=3, conaffinity=3, condim=4, **kw)
    return g


def _fromto_capsule(body, a, b, r: float, **kw):
    a, b = np.asarray(a, float), np.asarray(b, float)
    g = _add(body, "capsule", **kw)
    g.fromto = np.concatenate([a, b])
    g.size = [r, 0, 0]
    return g


@dataclasses.dataclass(frozen=True)
class Grip:
    center: np.ndarray
    away: np.ndarray
    size: float | None  # None：用整个物体的最大边长


def _build(kind: str, rng: np.random.Generator, rgba, scale: float = 1.0) -> tuple[mujoco.MjSpec, Grip]:
    """scale：所有尺寸乘上这个倍数（小物体）。返回模型和握持部位。"""
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="obj")

    def u(lo, hi):
        return scale * rng.uniform(lo, hi)
    kw = dict(rgba=rgba)
    grip = Grip(np.zeros(3), np.zeros(3), None)
    if kind == "box":
        h = np.sort([u(0.012, 0.035), u(0.015, 0.05), u(0.02, 0.075)])
        _add(body, "box", size=rng.permutation(h), **kw)
    elif kind == "cylinder":
        _add(body, "cylinder", size=[u(0.012, 0.04), u(0.015, 0.075), 0], **kw)
    elif kind == "sphere":
        _add(body, "sphere", size=[u(0.018, 0.045), 0, 0], **kw)
    elif kind == "capsule":
        _add(body, "capsule", size=[u(0.01, 0.03), u(0.01, 0.06), 0], **kw)
    elif kind == "ellipsoid":
        _add(body, "ellipsoid", size=[u(0.015, 0.05), u(0.015, 0.05), u(0.015, 0.05)], **kw)
    elif kind == "gamepad":  # 扁盒子加两个向下斜伸的握把
        hx, hy, hz = u(0.04, 0.06), u(0.022, 0.03), u(0.012, 0.02)
        _add(body, "box", size=[hx, hy, hz], **kw)
        r, reach = u(0.013, 0.02), u(0.025, 0.04)
        for s in (-1, 1):
            _fromto_capsule(body, [s * hx * 0.75, 0, 0], [s * (hx + 0.005), -(hy + reach), -0.004], r, **kw)
    elif kind == "dumbbell":  # 细杆两头各一个球
        L, rb, re = u(0.03, 0.06), u(0.008, 0.014), u(0.016, 0.03)
        _fromto_capsule(body, [-L, 0, 0], [L, 0, 0], rb, **kw)
        for s in (-1, 1):
            _add(body, "sphere", size=[re, 0, 0], pos=[s * L, 0, 0], **kw)
    elif kind == "lshape":  # 两块板拼成 L
        a, b, t, w = u(0.025, 0.05), u(0.02, 0.045), u(0.008, 0.015), u(0.015, 0.03)
        _add(body, "box", size=[a, w, t], pos=[0, 0, -b + t], **kw)
        _add(body, "box", size=[t, w, b], pos=[-a + t, 0, 0], **kw)
    elif kind == "tool":  # 螺丝刀：圆柱握把接一根细钢杆，沿 z 轴，包围盒中心在原点
        rh, lh = u(0.01, 0.017), u(0.035, 0.06)  # 握把半径、半长
        rs, ls = u(0.002, 0.004), u(0.025, 0.06)  # 杆半径、半长
        _add(body, "cylinder", size=[rh, lh, 0], pos=[0, 0, -ls], **kw)
        _add(body, "cylinder", size=[rs, ls, 0], pos=[0, 0, lh], name="shaft", **kw)
        grip = Grip(np.array([0.0, 0.0, -ls]), np.array([0.0, 0.0, 1.0]), 2 * rh)
    else:
        raise ValueError(kind)
    density = float(np.exp(rng.uniform(*np.log(DENSITY_RANGE))))
    for g in body.geoms:
        g.density = STEEL_DENSITY if g.name == "shaft" else density
    return spec, grip


def _half_extents(model: mujoco.MjModel) -> np.ndarray:
    """物体系里所有 geom 包围盒的并集，返回以原点为中心的半边长。"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
    for g in range(model.ngeom):
        c, h = model.geom_aabb[g, :3], model.geom_aabb[g, 3:]
        R = data.geom_xmat[g].reshape(3, 3)
        center = data.geom_xpos[g] + R @ c
        half = np.abs(R) @ h
        lo, hi = np.minimum(lo, center - half), np.maximum(hi, center + half)
    return np.maximum(np.abs(lo), np.abs(hi))


def _sphere_dirs(k: int) -> np.ndarray:
    """斐波那契球面上 k 个均匀分布的单位向量。"""
    i = np.arange(k) + 0.5
    z = 1 - 2 * i / k
    r = np.sqrt(1 - z**2)
    phi = np.pi * (1 + 5**0.5) * i
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def _geom_points(gtype: int, size: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """几何体自身坐标系里的表面点，包含各方向的最外点（角点、轮缘），保证任意方向上的最远点误差很小。"""
    G = mujoco.mjtGeom
    d = _sphere_dirs(k)
    if gtype == G.mjGEOM_SPHERE:
        return size[0] * d
    if gtype == G.mjGEOM_ELLIPSOID:
        # 椭球上在方向 n 的支撑点是 S²n/|Sn|，用它而不是 S·d，这样各方向的最远点都能采到
        sn = size * d
        return size * sn / np.linalg.norm(sn, axis=-1, keepdims=True)
    if gtype == G.mjGEOM_CAPSULE:
        return size[0] * d + np.sign(d[:, 2:3]) * np.array([0, 0, size[1]])
    if gtype == G.mjGEOM_CYLINDER:
        r, h = size[0], size[1]
        phi = 2 * np.pi * np.arange(k // 2) / (k // 2)
        rims = np.concatenate([np.stack([r * np.cos(phi), r * np.sin(phi), s * h * np.ones_like(phi)], -1)
                               for s in (-1, 1)])
        return rims[:k]
    if gtype == G.mjGEOM_BOX:
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        face = rng.uniform(-1, 1, (k - 8, 3))
        ax = rng.integers(0, 3, k - 8)
        face[np.arange(k - 8), ax] = rng.choice([-1.0, 1.0], k - 8)
        return np.concatenate([corners, face]) * size
    raise ValueError(gtype)


def _surface_points(model: mujoco.MjModel, rng: np.random.Generator) -> np.ndarray:
    """物体系里所有 geom 的表面点，凑够 N_POINTS 个。"""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    k = N_POINTS // model.ngeom
    pts = []
    for g in range(model.ngeom):
        local = _geom_points(model.geom_type[g], model.geom_size[g], k, rng)
        pts.append(data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T)
    pts = np.concatenate(pts)
    return np.concatenate([pts, pts[: N_POINTS - len(pts)]])


@functools.cache
def object_library(n: int = 128, seed: int = 0) -> ObjectLibrary:
    rng = np.random.default_rng(seed)
    assets, kinds, extents, masses, points, grips = [], [], [], [], [], []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        rgba = [*rng.uniform(0.1, 0.95, 3), 1.0]
        small = (i // len(KINDS)) % round(1 / SMALL_FRACTION) == 0
        spec, grip = _build(kind, rng, rgba, rng.uniform(*SMALL_SCALE) if small else 1.0)
        model = spec.copy().compile()
        mass = model.body_mass[1]
        if not MASS_RANGE[0] <= mass <= MASS_RANGE[1]:  # 按比例改密度，让质量落进范围
            scale = np.clip(mass, *MASS_RANGE) / mass
            for g in spec.body("obj").geoms:
                g.density *= scale
            model = spec.copy().compile()
        assets.append(MultiAsset(spec=spec))
        kinds.append(kind)
        extents.append(_half_extents(model))
        masses.append(model.body_mass[1])
        points.append(_surface_points(model, rng))
        grips.append(grip if grip.size is not None else Grip(grip.center, grip.away, 2 * extents[-1].max()))
    return ObjectLibrary(tuple(assets), tuple(kinds), np.array(extents), np.array(masses), np.array(points),
                         np.array([g.center for g in grips]), np.array([g.away for g in grips]),
                         np.array([g.size for g in grips]))


if __name__ == "__main__":
    lib = object_library()
    for k in KINDS:
        idx = [i for i, kk in enumerate(lib.kinds) if kk == k]
        e, m = lib.half_extents[idx] * 2000, lib.masses[idx] * 1000
        print(f"{k:10s} {len(idx):3d} 个  最大边长 {e.max(1).min():4.0f}–{e.max(1).max():4.0f} mm"
              f"  质量 {m.min():5.1f}–{m.max():5.1f} g")
