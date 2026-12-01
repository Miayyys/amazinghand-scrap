"""真机摄像头和分割：从 USB 摄像头读画面，按颜色分出手和物体，裁成 student 的 64×64 输入。

分割（第一版，按颜色）：
- 只看 ROI 框里的像素（框住手和递物体的区域，排除两侧和手一样白的墙）。
- 物体：色相在 obj_hue 范围内、饱和度够高的像素，取最大的连通块（再保留不小于它 20% 的块，
  物体可能被人手挡成几块）。默认色相 35–130（绿、青、蓝、紫），避开人手肤色（红橙）。
  测试时要用颜色鲜艳的物体。obj_h_lo 大于 obj_h_hi 表示跨过 180/0 的红色段，这时要把 obj_s_min
  调高（人手的饱和度比鲜红的塑料低）。
- 手：低饱和度、够亮的像素（白色打印件，含底座），去掉物体后取最大连通块，再填满内部的洞
  （舵机、螺丝这些深色零件；仿真的分割图里它们也算手），最后挖掉被物体挡住的部分。
- 以后可以换成 SAM 2 之类的分割模型，`segment` 的接口不变。

裁剪和仿真共用 `student.crop_masks`。
"""

from __future__ import annotations

import dataclasses
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from amazinghand.student import crop_masks

CONFIG_PATH = Path(__file__).resolve().parents[2] / "data" / "real" / "camera.json"


@dataclasses.dataclass
class SegConfig:
    roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)  # 画面比例 (x0, y0, x1, y1)
    hand_s_max: int = 50  # OpenCV HSV：H 0–180，S、V 0–255
    hand_v_min: int = 100
    obj_h_lo: int = 35
    obj_h_hi: int = 130
    obj_s_min: int = 90
    obj_v_min: int = 50
    min_obj_frac: float = 0.001  # 物体连通块至少占整幅画面的比例

    def save(self, path: Path = CONFIG_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> SegConfig:
        if not path.exists():
            return cls()
        d = json.loads(path.read_text())
        d["roi"] = tuple(d["roi"])
        return cls(**d)


_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def _components(mask: np.ndarray, min_area: int, keep_frac: float) -> np.ndarray:
    """保留面积不小于 min_area、且不小于最大块 keep_frac 倍的连通块（keep_frac=1 只留最大的）。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros_like(mask, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    big = areas.max()
    if big < min_area:
        return np.zeros_like(mask, dtype=bool)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = (areas >= max(min_area, keep_frac * big)) if keep_frac < 1 else (areas == big)
    return keep[labels]


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = np.zeros(mask.shape, np.uint8)
    cv2.drawContours(out, contours, -1, 1, thickness=cv2.FILLED)
    return out.astype(bool)


def segment(bgr: np.ndarray, cfg: SegConfig) -> tuple[np.ndarray, np.ndarray]:
    """返回整幅画面大小的手、物体二值图（bool）。"""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    roi = np.zeros((h, w), dtype=bool)
    x0, y0, x1, y1 = cfg.roi
    roi[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True

    if cfg.obj_h_lo <= cfg.obj_h_hi:
        hue = (H >= cfg.obj_h_lo) & (H <= cfg.obj_h_hi)
    else:  # 跨过 180/0（红色）：lo..180 加 0..hi
        hue = (H >= cfg.obj_h_lo) | (H <= cfg.obj_h_hi)
    obj = roi & hue & (S >= cfg.obj_s_min) & (V >= cfg.obj_v_min)
    obj = cv2.morphologyEx(obj.astype(np.uint8), cv2.MORPH_OPEN, _K3)
    obj = cv2.morphologyEx(obj, cv2.MORPH_CLOSE, _K7).astype(bool)
    obj = _components(obj, int(cfg.min_obj_frac * h * w), keep_frac=0.2)

    hand = roi & (S <= cfg.hand_s_max) & (V >= cfg.hand_v_min) & ~obj
    hand = cv2.morphologyEx(hand.astype(np.uint8), cv2.MORPH_OPEN, _K5)  # 去掉细的白线
    hand = cv2.morphologyEx(hand, cv2.MORPH_CLOSE, _K7).astype(bool)
    hand = _fill_holes(_components(hand, 1, keep_frac=1.0)) & ~obj
    return hand, obj


def crop(hand: np.ndarray, obj: np.ndarray) -> tuple[np.ndarray, bool]:
    """以手为中心裁剪缩放，返回 (2, 64, 64) float32 和手是否在画面里。"""
    img, valid = crop_masks(torch.from_numpy(hand)[None], torch.from_numpy(obj)[None])
    return img[0].numpy(), bool(valid[0])


@dataclasses.dataclass
class Frame:
    t: float  # 读到这一帧的时间（time.perf_counter）
    bgr: np.ndarray
    hand: np.ndarray
    obj: np.ndarray
    img: np.ndarray  # (2, 64, 64)
    valid: bool
    seq: int


class Camera:
    """后台线程不停地读帧、分割、裁剪，`latest()` 取最新一帧的结果。"""

    def __init__(self, device: str = "/dev/video2", width: int = 640, height: int = 480,
                 cfg: SegConfig | None = None):
        self.cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"打不开摄像头 {device}")
        self.cfg = cfg or SegConfig.load()
        self._lock = threading.Lock()
        self._frame: Frame | None = None
        self._stop = False
        self._seq = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop:
            ok, bgr = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            t = time.perf_counter()
            hand, obj = segment(bgr, self.cfg)
            img, valid = crop(hand, obj)
            self._seq += 1
            with self._lock:
                self._frame = Frame(t, bgr, hand, obj, img, valid, self._seq)

    def latest(self, timeout: float = 2.0) -> Frame:
        t0 = time.perf_counter()
        while True:
            with self._lock:
                f = self._frame
            if f is not None:
                return f
            if time.perf_counter() - t0 > timeout:
                raise RuntimeError("摄像头没有画面")
            time.sleep(0.005)

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
        self.cap.release()


def overlay(f: Frame) -> np.ndarray:
    """画面叠上分割结果（手绿、物体红）、ROI 框，右边贴上放大的 64×64 输入。"""
    vis = f.bgr.copy()
    vis[f.hand] = (0.5 * vis[f.hand] + (0, 127, 0)).astype(np.uint8)
    vis[f.obj] = (0.5 * vis[f.obj] + (0, 0, 127)).astype(np.uint8)
    return vis


def side_panel(f: Frame, height: int) -> np.ndarray:
    """student 实际看到的 64×64 输入（手绿、物体红），放大到 height 高。"""
    panel = np.zeros((64, 64, 3), np.uint8)
    panel[..., 1] = (f.img[0] * 255).astype(np.uint8)
    panel[..., 2] = (f.img[1] * 255).astype(np.uint8)
    return cv2.resize(panel, (height, height), interpolation=cv2.INTER_NEAREST)


def compose(f: Frame, cfg: SegConfig, text: str = "") -> np.ndarray:
    vis = overlay(f)
    h, w = vis.shape[:2]
    x0, y0, x1, y1 = cfg.roi
    cv2.rectangle(vis, (int(x0 * w), int(y0 * h)), (int(x1 * w) - 1, int(y1 * h) - 1), (255, 200, 0), 1)
    if text:
        cv2.putText(vis, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    if not f.valid:
        cv2.putText(vis, "HAND NOT FOUND", (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return np.concatenate([vis, side_panel(f, h)], 1)
