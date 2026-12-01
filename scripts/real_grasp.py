"""真机递物抓取：摄像头分割 + 舵机角 → student 策略 → 舵机，50 Hz 闭环。

用法：
  uv run python scripts/real_grasp.py preview
      只开摄像头，调分割：拖动滑条改阈值，r 框选 ROI，s 保存到 data/real/camera.json，q 退出。
  uv run python scripts/real_grasp.py run runs/student [--seconds 10] [--no-hand]
      手先 2 秒移到张开的 HOME 姿态。把物体拿到手心前（离手心 1 cm 左右、高过拇指，和仿真一样），
      看到物体连续 0.5 秒后自动开始（空格或终端回车强制开始）。策略跑 --seconds 秒后手指停在
      最后的位置，按 o 或终端回车（或等 --hold_max 秒）张开手、关扭矩。按键要先点一下图像窗口让它有焦点。任何时候按 q / Esc 中止：张开、关扭矩。
      --no-hand：不连舵机，假设舵机完全跟上指令，只看策略对画面的反应。
  uv run python scripts/real_grasp.py grip [pinch2|pinch3|tripod|oppose|fist] [--close_time 1.0]
      不用策略，测这只手能不能用固定手型拿住物体（和仿真里的脚本测试对照）。手先张开，
      把物体拿到位置上（pinch2/pinch3/tripod/oppose 放在拇指和食指、中指指尖之间，fist 放在手心前），终端按回车，
      手指 --close_time 秒合到过闭合的手型（被物体挡住就停在物体上），再松开你的手，看物体掉不掉；
      再按回车张开，可以接着测下一个，输入 q 回车结束。负载持续超过 --max_load 达 --max_load_time 秒自动张开。
  记录存到 data/real/grasp_<时间>.npz、同名 .mp4（叠加分割结果和 student 的 64×64 输入）和 _cam.mp4
  （原始画面，可以做展示）。视频从开始前 3 秒（递物体的过程）录到张开手，回放速度和真实一致。

和仿真对齐的地方：
- 本体感知按仿真的观测排列：舵机角 4 帧 [t-3..t]、网络原始输出 4 帧 [t-4..t-1]，取前 net.n_proprio 维
  （维数按检查点里存的 n_proprio）；
  开始时舵机角历史全填当前读数、动作历史全 0（仿真重置时也是这样）。
- 动作：flex/abd 目标 = 上一步目标 + ACTION_SCALE·clip(a, ±1)，在 FLEX_RANGE、ABD_RANGE 里限幅，从 HOME 开始积分。
- GRU 状态在开始时清零；仿真回合一开始物体就在手心前，所以等看到物体再开始。
"""

import argparse
import collections
import dataclasses
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from amazinghand.finger_space import ABD_RANGE, FLEX_RANGE, to_motors
from amazinghand.grasp_env import HOME_ABD, HOME_FLEX, HOME_MOTORS
from amazinghand.hand_sim import ACTION_SCALE, CONTROL_DT
from amazinghand.real_camera import CONFIG_PATH, Camera, SegConfig, compose
from amazinghand.student import IMG, load_student

OUT = Path(__file__).resolve().parents[1] / "data" / "real"
WIN = "real_grasp"
FA_LO = np.concatenate([np.full(4, FLEX_RANGE[0]), np.full(4, ABD_RANGE[0])])
FA_HI = np.concatenate([np.full(4, FLEX_RANGE[1]), np.full(4, ABD_RANGE[1])])
TRACKBARS = [("hand_s_max", 255), ("hand_v_min", 255), ("obj_h_lo", 180), ("obj_h_hi", 180),
             ("obj_s_min", 255), ("obj_v_min", 255)]


def preview(args) -> None:
    cfg = SegConfig.load()
    cam = Camera(args.camera, cfg=cfg)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    for name, hi in TRACKBARS:
        cv2.createTrackbar(name, WIN, getattr(cfg, name), hi, lambda v: None)
    print("滑条调阈值；r 框选 ROI（拖框后回车）；s 保存；q 退出")
    try:
        while True:
            for name, _ in TRACKBARS:
                setattr(cfg, name, cv2.getTrackbarPos(name, WIN))
            f = cam.latest()
            obj_px = int(f.img[1].sum())
            cv2.imshow(WIN, compose(f, cfg, f"object px in crop: {obj_px}"))
            k = cv2.waitKey(30) & 0xFF
            if k == ord("r"):
                x, y, w, h = cv2.selectROI(WIN, f.bgr, showCrosshair=False)
                H, W = f.bgr.shape[:2]
                if w > 0 and h > 0:
                    cfg.roi = (x / W, y / H, (x + w) / W, (y + h) / H)
            elif k == ord("s"):
                cfg.save()
                print(f"已保存：{dataclasses.asdict(cfg)}")
            elif k in (ord("q"), 27):
                break
    finally:
        cam.close()
        cv2.destroyAllWindows()


class EnterKey:
    """终端里按回车也算按键（图像窗口没有键盘焦点时用）。stdin 不是终端时不起作用。"""

    def __init__(self):
        self.pressed = threading.Event()
        if sys.stdin is not None and sys.stdin.isatty():
            threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        for _ in sys.stdin:
            self.pressed.set()

    def take(self) -> bool:
        hit = self.pressed.is_set()
        self.pressed.clear()
        return hit


class FakeHand:
    """--no-hand：假设舵机完全跟上指令。"""

    def __init__(self):
        self.q = HOME_MOTORS.copy()

    def enable_holding(self):
        return self.q.copy()

    def move_to(self, target, duration, **_):
        self.q = np.asarray(target, float).copy()

    def read_positions(self):
        return self.q.copy()

    def read_loads(self):
        return np.zeros(8)

    def write_goal(self, q):
        self.q = np.asarray(q, float).copy()

    def set_torque(self, on):
        pass

    def close(self):
        pass


D = np.deg2rad
# 固定手型：flex [食指, 中指, 无名指, 拇指]，abd 同序。都比碰上物体所需的角度多弯一些，靠舵机的力压住物体。
GRIPS = {
    "pinch2": (D([90, -30, -30, 50]), D([0, 0, 0, 20])),
    "pinch3": (D([90, 90, -30, 50]), D([0, 0, 0, 20])),
    "fist": (D([90, 90, 90, 50]), D([0, 0, 0, 20])),
    # 食指、中指往中间并拢（abd -20° / +20°），拇指顶在两指之间。仿真里拇指和中指远节最近只有约 2 cm，
    # 所以适合 2.5–3.5 cm 粗的东西
    "tripod": (D([60, 60, -30, 60]), D([-20, 20, 0, 20])),
    # 拇指侧摆到舵机极限（70°，motor1 到 90°），拇指尖挪到食指和中指之间偏食指的位置，中指往拇指这边摆
    "oppose": (D([85, 75, -30, 20]), D([0, -15, 0, 70])),
}


def grip(args) -> None:
    from amazinghand.real_hand import RealHand

    target = to_motors(*GRIPS[args.grip])
    hand = RealHand(args.port)
    lines = []
    threading.Thread(target=lambda: [lines.append(ln.strip()) for ln in sys.stdin], daemon=True).start()

    def wait_enter() -> str:
        while not lines:
            time.sleep(0.02)
        return lines.pop(0)

    move = dict(max_load=args.max_load, max_load_time=args.max_load_time, max_track_err=np.pi)
    try:
        q0 = hand.enable_holding()
        print(f"使能扭矩，当前舵机角(°) {np.round(np.rad2deg(q0), 1)}；2 秒移到张开的手型")
        hand.move_to(HOME_MOTORS, 2.0)
        where = {"pinch2": "拇指和食指指尖之间", "pinch3": "拇指和食指指尖之间", "tripod": "拇指和并拢的食指、中指指尖之间",
                 "oppose": "拇指和食指、中指指尖之间",
                 "fist": "手心前"}[args.grip]
        while True:
            print(f"\n[{args.grip}] 把物体拿到{where}，回车合拢（q 回车结束）")
            if wait_enter() == "q":
                break
            hand.move_to(target, args.close_time, **move)
            print("合好了，松开你的手看物体掉不掉；回车张开")
            over = np.zeros(8)
            peak = np.zeros(8)
            last = time.perf_counter()
            while not lines:
                load = np.abs(hand.read_loads())
                now = time.perf_counter()
                peak = np.maximum(peak, load)
                over = np.where(load > args.max_load, over + now - last, 0.0)
                last = now
                if over.max() >= args.max_load_time:
                    print(f"负载持续过高 {load.astype(int)}，自动张开")
                    break
                time.sleep(0.1)
            if lines:
                lines.pop(0)
            q = hand.read_positions()
            print(f"保持期间最大负载（食指/中指/无名指/拇指 ×2）：{peak.astype(int)}")
            print(f"停住的手指角度 flex(°)：{np.round(np.rad2deg((q[0::2] - q[1::2]) / 2), 0)}")
            hand.move_to(HOME_MOTORS, 1.0, read_load=False)
    except KeyboardInterrupt:
        print("中止")
    finally:
        print("张开手、关扭矩")
        try:
            hand.move_to(HOME_MOTORS, 1.5, read_load=False)
        finally:
            hand.set_torque(False)
            hand.close()


def write_video(path: Path, frames: list, idx: int, fps: int = 20) -> None:
    """frames 是 (画面时间, 叠加画面, 原始画面)，按画面时间重采样成 fps 帧/秒，回放速度和真实一致。"""
    ts = np.array([fr[0] for fr in frames])
    hh, ww = frames[0][idx].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (ww, hh))
    for t in np.arange(ts[0], ts[-1], 1.0 / fps):
        vw.write(frames[np.searchsorted(ts, t, side="right") - 1][idx])
    vw.release()


def run(args) -> None:
    if not CONFIG_PATH.exists():
        sys.exit(f"还没有分割设置（{CONFIG_PATH}）。先跑 preview，框好 ROI 按 s 保存。")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    ckpt = Path(args.student)
    if ckpt.is_dir():
        ckpt = max(ckpt.glob("student_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    net = load_student(ckpt, device)
    print(f"student：{ckpt}")

    def policy(img, valid, prop, h):
        with torch.no_grad():
            a, h = net(torch.as_tensor(img, device=device)[None, None],
                       torch.tensor([[valid]], device=device),
                       torch.as_tensor(prop, dtype=torch.float32, device=device)[None, None], h)
        return a[0, 0].cpu().numpy().astype(np.float64), h

    # 预热（第一次调用 cuDNN 要选算法）
    h0 = net.initial_state(1, device)
    for _ in range(3):
        policy(np.zeros((2, IMG, IMG), np.float32), False, np.zeros(net.n_proprio, np.float32), h0)

    cam = Camera(args.camera)
    if args.no_hand:
        hand = FakeHand()
    else:
        from amazinghand.real_hand import RealHand
        hand = RealHand(args.port)
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WIN, cv2.WND_PROP_TOPMOST, 1)
    enter = EnterKey()

    log = {k: [] for k in ("t", "phase", "q", "a", "target", "load", "img", "valid", "cam_seq", "cam_age",
                           "step_ms")}
    # (画面时间, 叠加后的画面, 原始画面)；等物体时只留最近 3 秒，录下递过来的过程
    frames = collections.deque(maxlen=90)
    last_seq = -1
    t0 = time.perf_counter()

    def show(f, text):
        vis = compose(f, cam.cfg, text)
        cv2.imshow(WIN, vis)
        return vis, cv2.waitKey(1) & 0xFF

    try:
        q0 = hand.enable_holding()
        print(f"使能扭矩，当前舵机角(°) {np.round(np.rad2deg(q0), 1)}；2 秒移到 HOME")
        hand.move_to(HOME_MOTORS, 2.0)
        time.sleep(0.5)

        # ---- 等物体 ----
        print("把物体拿到手心前（离手心 1 cm 左右，高过拇指）。连续看到 0.5 秒自动开始；空格或回车强制开始；q 中止"
              "（按键前先点一下图像窗口）")
        seen = 0
        while True:
            f = cam.latest()
            obj_px = float(f.img[1].sum())
            seen = seen + 1 if (f.valid and obj_px >= args.min_obj_px) else 0
            vis, k = show(f, f"WAITING  object px {obj_px:.0f}")
            if f.seq != last_seq:
                last_seq = f.seq
                frames.append((f.t, vis, f.bgr))
            if k in (ord("q"), 27):
                raise KeyboardInterrupt
            if seen >= 0.5 / 0.03 or k == ord(" ") or enter.take():
                break
            time.sleep(0.03)

        frames = list(frames)

        # ---- 策略闭环 ----
        print(f"开始！策略跑 {args.seconds} 秒")
        fa = np.concatenate([HOME_FLEX, HOME_ABD])
        q = hand.read_positions()
        q_hist = np.tile(q, (4, 1))
        a_hist = np.zeros((4, 8))
        h = net.initial_state(1, device)
        load = np.zeros(8)
        over = 0.0
        n_steps = int(round(args.seconds / CONTROL_DT))
        t_start = time.perf_counter()
        stop_reason = "时间到"
        for k in range(n_steps):
            t_k = time.perf_counter()
            q = hand.read_positions()
            q_hist = np.roll(q_hist, -1, 0)
            q_hist[-1] = q
            f = cam.latest()
            prop = np.concatenate([q_hist.ravel(), a_hist.ravel()])[:net.n_proprio]
            a, h = policy(f.img, f.valid, prop, h)
            a_hist = np.roll(a_hist, -1, 0)
            a_hist[-1] = a
            fa = np.clip(fa + ACTION_SCALE * np.clip(a, -1.0, 1.0), FA_LO, FA_HI)
            target = to_motors(fa[:4], fa[4:])
            hand.write_goal(target)
            load = hand.read_loads()
            over = over + CONTROL_DT if np.abs(load).max() >= args.max_load else 0.0

            log["t"].append(t_k - t0)
            log["phase"].append(1)
            log["q"].append(q)
            log["a"].append(a)
            log["target"].append(target)
            log["load"].append(load)
            log["img"].append((f.img * 255).astype(np.uint8))
            log["valid"].append(f.valid)
            log["cam_seq"].append(f.seq)
            log["cam_age"].append(t_k - f.t)
            if f.seq != last_seq and k % 2 == 0:  # 显示和录像约 25 Hz
                last_seq = f.seq
                vis, key = show(f, f"POLICY {t_k - t_start:4.1f}s  max load {np.abs(load).max():.0f}")
                frames.append((f.t, vis, f.bgr))
                if key in (ord("q"), 27):
                    stop_reason = "按键中止"
                    break
            if over >= args.max_load_time:
                stop_reason = f"负载 ≥ {args.max_load:.0f} 持续 {args.max_load_time} 秒"
                break
            log["step_ms"].append((time.perf_counter() - t_k) * 1e3)
            sleep = t_start + (k + 1) * CONTROL_DT - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
        print(f"策略结束：{stop_reason}")

        # ---- 保持 ----
        if stop_reason == "时间到":
            enter.take()
            print(f"手指停在最后的位置。在图像窗口按 o 或在终端按回车张开手（{args.hold_max:.0f} 秒后自动张开）")
            t_hold = time.perf_counter()
            while time.perf_counter() - t_hold < args.hold_max:
                f = cam.latest()
                load = hand.read_loads()
                log["t"].append(time.perf_counter() - t0)
                log["phase"].append(2)
                log["q"].append(hand.read_positions())
                log["a"].append(np.zeros(8))
                log["target"].append(target)
                log["load"].append(load)
                log["img"].append((f.img * 255).astype(np.uint8))
                log["valid"].append(f.valid)
                log["cam_seq"].append(f.seq)
                log["cam_age"].append(time.perf_counter() - f.t)
                vis, key = show(f, f"HOLD {time.perf_counter() - t_hold:4.1f}s  max load {np.abs(load).max():.0f}"
                                   "  [o] open")
                if f.seq != last_seq:
                    last_seq = f.seq
                    frames.append((f.t, vis, f.bgr))
                if key in (ord("o"), ord("q"), 27) or enter.take():
                    break
                time.sleep(0.03)
    except KeyboardInterrupt:
        print("中止")
    finally:
        print("张开手、关扭矩")
        try:
            hand.move_to(HOME_MOTORS, 1.5, read_load=False)
        finally:
            hand.set_torque(False)
            hand.close()
            cam.close()
            cv2.destroyAllWindows()

    if not log["t"]:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / time.strftime("grasp_%Y%m%d-%H%M%S")
    np.savez_compressed(stem.with_suffix(".npz"), checkpoint=str(ckpt), no_hand=args.no_hand,
                        seg_cfg=str(dataclasses.asdict(cam.cfg)),
                        **{k: np.array(v) for k, v in log.items()})
    if frames:
        write_video(stem.with_suffix(".mp4"), frames, 1)
        write_video(stem.with_name(stem.name + "_cam.mp4"), frames, 2)
    step = np.array(log["step_ms"])
    age = np.array(log["cam_age"])[np.array(log["phase"]) == 1]
    loads = np.abs(np.array(log["load"]))
    print(f"记录：{stem}.npz / .mp4（叠加分割）/ _cam.mp4（原始画面）")
    if len(step):
        print(f"每步耗时 ms：中位 {np.median(step):.1f}，最大 {step.max():.1f}（{(step > 20).mean():.0%} 超过 20 ms）")
    if len(age):
        print(f"画面延迟 ms：中位 {np.median(age) * 1e3:.0f}，最大 {age.max() * 1e3:.0f}")
    print(f"负载最大值（按仿真顺序 食指/中指/无名指/拇指 ×2）：{loads.max(0).astype(int)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("preview")
    p.add_argument("--camera", default="/dev/video2")
    r = sub.add_parser("run")
    r.add_argument("student", help="student 检查点文件或目录（取最新的）")
    r.add_argument("--seconds", type=float, default=10.0)
    r.add_argument("--no_hand", "--no-hand", action="store_true")
    r.add_argument("--camera", default="/dev/video2")
    r.add_argument("--port", default="/dev/ttyACM0")
    r.add_argument("--min_obj_px", type=float, default=30.0, help="64×64 输入里物体至少这么多像素才算看到")
    r.add_argument("--max_load", type=float, default=900.0)
    r.add_argument("--max_load_time", type=float, default=3.0, help="负载持续超过 max_load 这么久就停")
    r.add_argument("--hold_max", type=float, default=20.0)
    g = sub.add_parser("grip")
    g.add_argument("grip", nargs="?", default="pinch2", choices=list(GRIPS))
    g.add_argument("--close_time", type=float, default=1.0)
    g.add_argument("--port", default="/dev/ttyACM0")
    g.add_argument("--max_load", type=float, default=900.0)
    g.add_argument("--max_load_time", type=float, default=3.0)
    args = ap.parse_args()
    {"preview": preview, "run": run, "grip": grip}[args.cmd](args)


if __name__ == "__main__":
    main()
