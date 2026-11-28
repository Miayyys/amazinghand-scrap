"""用真机激励日志辨识仿真里的舵机参数（基于 mujoco.sysid）。

8 个舵机共用一组参数。延迟不进 Gauss-Newton，而是在外层做一维网格搜索：
把指令时间戳整体后移 delay，再拟合其余参数，取残差最小的那个 delay。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
from mujoco import sysid

ROOT = Path(__file__).resolve().parents[2]
SCENE = ROOT / "models" / "amazinghand" / "scene.xml"

MOTOR_JOINTS = [f"finger{f}_motor{m}" for f in range(1, 5) for m in (1, 2)]


@dataclass
class Segment:
    name: str
    t_cmd: np.ndarray  # (T,) 指令下发时刻
    t_meas: np.ndarray  # (T,) 位置读取时刻（取读 8 个舵机的中点）
    cmd: np.ndarray  # (T, 8)
    q: np.ndarray  # (T, 8)


def load_segments(path: str | Path) -> list[Segment]:
    d = np.load(path)
    t_meas = d["t_read"].mean(axis=1)
    return [
        Segment(str(name), d["t_cmd"][a:b], t_meas[a:b], d["cmd"][a:b], d["q"][a:b])
        for name, (a, b) in zip(d["segment_names"], d["segment_bounds"])
    ]


def base_spec() -> mujoco.MjSpec:
    """竖直放置的手（上游 scene.xml），加上 8 个舵机关节的位置传感器，去掉地面和视觉网格加速。"""
    spec = mujoco.MjSpec.from_file(str(SCENE))
    spec.delete(spec.geom("floor"))
    for j in MOTOR_JOINTS:
        s = spec.add_sensor(name=f"{j}_pos")
        s.type = mujoco.mjtSensor.mjSENS_JOINTPOS
        s.objtype = mujoco.mjtObj.mjOBJ_JOINT
        s.objname = j
    # 不用 sysid.remove_visuals：它会删掉网格资源，而碰撞体要用网格拟合形状。
    for g in list(spec.geoms):
        if g.classname.name == "visual":
            spec.delete(g)
    return spec


def _passive_joints(spec: mujoco.MjSpec) -> list[str]:
    return [j.name for j in spec.joints if j.name.startswith("passive")]


# SCS0009 规格（6 V）：堵转扭矩 2.3 kg·cm，空载速度 0.1 s/60°。
STALL_TORQUE = 2.3 * 9.81 / 100  # ≈ 0.2256 N·m
NO_LOAD_SPEED = np.deg2rad(60) / 0.1  # ≈ 10.47 rad/s


def build_parameters(spec: mujoco.MjSpec) -> sysid.ParameterDict:
    """舵机模型：P/D 控制器输出被截断到 ±forcerange（PWM 占空比饱和），再减去反电动势。

        τ = clip(kp·(q_cmd − q) − kv·q̇, ±forcerange) − damping·q̇ − 摩擦

    反电动势用舵机关节的 damping 表示：它不受 forcerange 截断，所以能产生速度上限
    （约 forcerange / damping）。位置执行器自带的 kv 在饱和时会被一起截断，做不到这一点。

    上游模型给所有关节（包括没有转子的被动连杆关节）都设了 armature=0.005、frictionloss=0.1，
    比连杆本身的转动惯量（约 5e-5 kg·m²）大两个数量级，所以被动关节的这两项也要辨识。
    """
    passive = _passive_joints(spec)

    def each_motor(fn):
        def modifier(s, p):
            for j in MOTOR_JOINTS:
                fn(s, j, float(p.value[0]))

        return modifier

    def set_forcerange(s, j, v):
        a = s.actuator(j)
        a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.forcerange = [-v, v]

    def each_passive(attr):
        def modifier(s, p):
            for j in passive:
                setattr(s.joint(j), attr, float(p.value[0]))

        return modifier

    def motor_attr(attr):
        return each_motor(lambda s, j, v: setattr(s.joint(j), attr, v))

    P = sysid.Parameter
    params = sysid.ParameterDict()
    params.add(P("kp", nominal=5.0, min_value=0.1, max_value=1000.0, modifier=each_motor(sysid.apply_pgain)))
    params.add(P("kv", nominal=0.01, min_value=0.0, max_value=5.0, modifier=each_motor(sysid.apply_dgain)))
    params.add(P("forcerange", nominal=STALL_TORQUE, min_value=0.01, max_value=5.0,
                 modifier=each_motor(set_forcerange)))
    # MuJoCo 4 里 joint.damping 是 [线性, 高阶多项式系数...]，只设线性项。
    params.add(P("damping", nominal=STALL_TORQUE / NO_LOAD_SPEED, min_value=0.0, max_value=0.5,
                 modifier=each_motor(lambda s, j, v: setattr(s.joint(j), "damping", [v, 0.0, 0.0]))))
    params.add(P("armature", nominal=1e-3, min_value=1e-4, max_value=0.05, modifier=motor_attr("armature")))
    params.add(P("frictionloss", nominal=0.01, min_value=0.0, max_value=0.2, modifier=motor_attr("frictionloss")))
    params.add(P("passive_armature", nominal=1e-5, min_value=1e-7, max_value=5e-3,
                 modifier=each_passive("armature")))
    params.add(P("passive_frictionloss", nominal=1e-3, min_value=0.0, max_value=0.05,
                 modifier=each_passive("frictionloss")))
    return params


def _settled_qpos(model: mujoco.MjModel, motor_q: np.ndarray) -> np.ndarray:
    """闭链的完整 qpos：舵机保持在 motor_q，让被动关节在等式约束下收敛。"""
    d = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, d, 0)
    adr = [model.joint(j).qposadr[0] for j in MOTOR_JOINTS]
    d.qpos[adr] = motor_q
    d.ctrl[:] = motor_q
    for _ in range(int(0.5 / model.opt.timestep)):
        mujoco.mj_step(model, d)
    d.qpos[adr] = motor_q
    return d.qpos.copy()


def _delayed_zoh(t_cmd: np.ndarray, cmd: np.ndarray, delay: float) -> tuple[np.ndarray, np.ndarray]:
    """把指令序列变成"延迟 delay 后零阶保持"的形式，时间从 0 开始。

    mujoco.sysid 的 rollout 从控制序列的第一个时间点开始，并对控制做线性插值：
    - 直接平移时间戳不会产生延迟（测量也会按 rollout 的时间窗对齐），所以在 0 时刻先保持初始指令；
    - 每条指令在下一条到来前再插一个同值的点，让线性插值等价于零阶保持（舵机收到的是阶跃）。
    """
    t = t_cmd - t_cmd[0] + delay
    t_next = np.append(t[1:], t[-1] + np.median(np.diff(t)))
    times = np.stack([t, t_next - 1e-4], axis=1).ravel()
    data = np.repeat(cmd, 2, axis=0)
    if delay > 0:
        times = np.concatenate([[0.0], times])
        data = np.concatenate([cmd[:1], data])
    return times, data


def to_model_sequences(segments: list[Segment], spec: mujoco.MjSpec, delay: float) -> sysid.ModelSequences:
    """每段一条序列，时间从该段第一条指令算起；舵机在 delay 秒之后才收到指令。"""
    model = spec.compile()
    names, init, ctrl, meas = [], [], [], []
    for seg in segments:
        t0 = seg.t_cmd[0]
        names.append(seg.name)
        init.append(sysid.create_initial_state(model, _settled_qpos(model, seg.q[0])))
        ctrl.append(sysid.TimeSeries.from_control_names(*_delayed_zoh(seg.t_cmd, seg.cmd, delay), model))
        meas.append(sysid.TimeSeries.from_names(seg.t_meas - t0, seg.q, model))
    return sysid.ModelSequences(
        name="amazinghand", spec=spec, sequence_name=names,
        initial_state=init, control=ctrl, sensordata=meas,
    )


def rmse_deg(params: sysid.ParameterDict, seqs: sysid.ModelSequences) -> float:
    """所有序列、所有舵机的位置 RMSE（度）。

    不能直接用优化器的残差：mujoco.sysid 会把残差除以每路实测信号的范数。
    """
    fn = sysid.build_residual_fn(models_sequences=[seqs], return_pred_all=True)
    _, preds, meas = fn(params.as_vector(), params)  # 每组 ModelSequences 一个列表
    err = np.concatenate([(m.data - p.data).ravel() for pg, mg in zip(preds, meas) for p, m in zip(pg, mg)])
    return float(np.rad2deg(np.sqrt(np.mean(err**2))))


def identify(
    segments: list[Segment],
    delay: float,
    init: dict[str, float] | None = None,
    fixed: dict[str, float] | None = None,
    max_iters: int = 60,
    verbose: bool = False,
):
    """init 给出起始参数（覆盖 build_parameters 里的 nominal）；问题有多个局部极小，起点很重要。
    fixed 里的参数取固定值、不参与优化。"""
    spec = base_spec()
    seqs = to_model_sequences(segments, spec, delay)
    params = build_parameters(spec)
    for k, v in (init or {}).items():
        params[k].value[:] = v
    for k, v in (fixed or {}).items():
        params[k].value[:] = v
        params[k].frozen = True
    fn = sysid.build_residual_fn(models_sequences=[seqs])
    opt_params, result = sysid.optimize(params, fn, optimizer="mujoco", max_iters=max_iters, verbose=verbose)
    return opt_params, result, seqs
