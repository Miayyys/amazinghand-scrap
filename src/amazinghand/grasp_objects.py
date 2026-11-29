"""抓取任务的物体库：随机大小的基本形状和几种组合形状，交给 MultiAssetDevice 按世界分配。

大小和重量参照用户手边的物体：药瓶（Ø51×65 mm，约 20 g）、耳机仓、鼠标（约 100 g）、手柄（约 15 cm、
约 250 g）、玩偶。密度在 60–700 kg/m³ 之间按对数均匀取，质量限制在 8–280 g。
"""

from __future__ import annotations

import dataclasses
import functools

import mujoco
import numpy as np
from reaf.simulation.torch import MultiAsset

KINDS = ("box", "cylinder", "sphere", "capsule", "ellipsoid", "gamepad", "dumbbell", "lshape")
MASS_RANGE = (0.008, 0.28)
DENSITY_RANGE = (60.0, 700.0)


@dataclasses.dataclass(frozen=True)
class ObjectLibrary:
    assets: tuple[MultiAsset, ...]
    kinds: tuple[str, ...]
    half_extents: np.ndarray  # (n, 3) 物体系里包围盒的半边长（包围盒以物体系原点为中心）
    masses: np.ndarray  # (n,)


def _add(body, kind: str, **kw):
    t = {
        "box": mujoco.mjtGeom.mjGEOM_BOX, "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE, "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
        "ellipsoid": mujoco.mjtGeom.mjGEOM_ELLIPSOID,
    }[kind]
    g = body.add_geom(type=t, contype=3, conaffinity=3, **kw)
    return g


def _fromto_capsule(body, a, b, r: float, **kw):
    a, b = np.asarray(a, float), np.asarray(b, float)
    g = _add(body, "capsule", **kw)
    g.fromto = np.concatenate([a, b])
    g.size = [r, 0, 0]
    return g


def _build(kind: str, rng: np.random.Generator, rgba) -> mujoco.MjSpec:
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="obj")
    u = rng.uniform
    kw = dict(rgba=rgba)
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
    else:
        raise ValueError(kind)
    density = float(np.exp(u(*np.log(DENSITY_RANGE))))
    for g in body.geoms:
        g.density = density
    return spec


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


@functools.cache
def object_library(n: int = 128, seed: int = 0) -> ObjectLibrary:
    rng = np.random.default_rng(seed)
    assets, kinds, extents, masses = [], [], [], []
    for i in range(n):
        kind = KINDS[i % len(KINDS)]
        rgba = [*rng.uniform(0.1, 0.95, 3), 1.0]
        spec = _build(kind, rng, rgba)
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
    return ObjectLibrary(tuple(assets), tuple(kinds), np.array(extents), np.array(masses))


if __name__ == "__main__":
    lib = object_library()
    for k in KINDS:
        idx = [i for i, kk in enumerate(lib.kinds) if kk == k]
        e, m = lib.half_extents[idx] * 2000, lib.masses[idx] * 1000
        print(f"{k:10s} {len(idx):3d} 个  最大边长 {e.max(1).min():4.0f}–{e.max(1).max():4.0f} mm"
              f"  质量 {m.min():5.1f}–{m.max():5.1f} g")
