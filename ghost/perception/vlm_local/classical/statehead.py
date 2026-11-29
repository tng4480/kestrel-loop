"""Learned part-state head (statehead): a small crop network on the detector's boxes that reads, per part and per
camera view, the bolt head-centre / shank-tip points, the part centre, the nut / washer axis direction, the pose
class (bolt lying / standing / leaning / head_up; nut / washer flat / on_edge / tilted) and the kit size.

Behind RC_STATEHEAD (sub9-build: default 1). Weights: <weights>/perception/statehead.ts (TorchScript) + statehead.json (meta).
Pure function of the images and boxes; no network; torch only.

Keypoint convention (engine geometry, NOT the YOLO kp1 / kp2 convention): head = bolt body x = +L/2 (head centre),
tip = body x = -(L + hh)/2 (shank end); nut / washer centre = body origin; ax = body origin + r * body z (r = half
across-flats / half outer diameter): only its 2D direction is used (sign-free).

Fusion across views (fuse_point) is ray triangulation with a centre vote: every pair of views gives a candidate
point, the one with the most rays within `cut` (6 mm) wins, and its inlier rays are re-triangulated with confidence
weights.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

IN = 128
HM = 32
BOX_SCALE = 1.4
BOX_PAD = 8.0
MIN_SIDE = 24.0
CAMS = ("left", "right", "wrist")
KITS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
        "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33")
BOLT_CLS = ("lying", "standing", "leaning", "head_up")
FLAT_CLS = ("flat", "on_edge", "tilted")
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255.0
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255.0


def enabled() -> bool:
    return os.environ.get("RC_STATEHEAD", "1").strip() == "1"


def crop_affine(box) -> tuple[float, float, float]:
    """(s, ox, oy): crop_uv = (image_uv - (ox, oy)) * s for the IN x IN network crop of a detector box."""
    x0, y0, x1, y1 = (float(v) for v in box)
    side = max(MIN_SIDE, BOX_SCALE * max(x1 - x0, y1 - y0) + BOX_PAD)
    return IN / side, 0.5 * (x0 + x1) - 0.5 * side, 0.5 * (y0 + y1) - 0.5 * side


def side_features(box, cam: str, w: int, h: int) -> np.ndarray:
    x0, y0, x1, y1 = (float(v) for v in box)
    side = max(MIN_SIDE, BOX_SCALE * max(x1 - x0, y1 - y0) + BOX_PAD)
    f = [math.log(side / 100.0), 0.5 * (x0 + x1) / w - 0.5, 0.5 * (y0 + y1) / h - 0.5,
         (x1 - x0) / max(1.0, (y1 - y0)) - 1.0]
    f += [1.0 if cam == c else 0.0 for c in CAMS]
    return np.asarray(f, np.float32)


NFEAT = 7


def warp(img: np.ndarray, aff, size: int = IN) -> np.ndarray:
    import cv2
    s, ox, oy = aff
    M = np.array([[s, 0, -ox * s], [0, s, -oy * s]], np.float32)
    return cv2.warpAffine(img, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0))


def to_tensor_batch(crops: list[np.ndarray]) -> np.ndarray:
    x = (np.stack(crops).astype(np.float32) - MEAN) / STD
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


# ----------------------------------------------------------------------------------------------- runtime

class StateHead:
    def __init__(self, path: Path):
        import torch
        self.torch = torch
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = torch.jit.load(str(path), map_location=self.dev).eval()
        meta = path.with_suffix(".json")
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}
        # RC_FP32_STRICT=1 (default off): keep the head in FP32 on the GPU (judging-GPU numerics study)
        self.half = self.dev.type == "cuda" and os.environ.get("RC_FP32_STRICT", "0") != "1"
        if self.half:
            self.model = self.model.half()

    def predict(self, items: list[tuple[str, np.ndarray, Any]]) -> list[dict]:
        """items: (cam, image HxWx3 uint8 RGB, box xyxy) -> per item: kit / class probabilities and image-pixel
        keypoints head / tip / ctr / ax with a sharpness confidence in [0, 1]."""
        if not items:
            return []
        torch = self.torch
        crops, feats, affs = [], [], []
        for cam, img, box in items:
            h, w = img.shape[:2]
            aff = crop_affine(box)
            crops.append(warp(img, aff))
            feats.append(side_features(box, cam, w, h))
            affs.append(aff)
        x = torch.from_numpy(to_tensor_batch(crops)).to(self.dev)
        f = torch.from_numpy(np.stack(feats)).to(self.dev)
        if getattr(self, "half", self.dev.type == "cuda"):
            x, f = x.half(), f.half()
        with torch.inference_mode():
            kit, bcls, fcls, kp, kconf = self.model(x, f)
        kit = torch.softmax(kit.float(), 1).cpu().numpy()
        bcls = torch.softmax(bcls.float(), 1).cpu().numpy()
        fcls = torch.softmax(fcls.float(), 1).cpu().numpy()
        kp = kp.float().cpu().numpy()          # (N, 4, 2) crop pixels
        kconf = kconf.float().cpu().numpy()    # (N, 4)
        out = []
        for i, (s, ox, oy) in enumerate(affs):
            pts = kp[i] / s + np.array([ox, oy])
            out.append({"kit_p": kit[i], "kit": KITS[int(kit[i].argmax())], "bolt_p": bcls[i], "flat_p": fcls[i],
                        "head": pts[0], "tip": pts[1], "ctr": pts[2], "ax": pts[3], "kconf": kconf[i]})
        return out


_HEAD: dict[str, Any] = {}


def get(weights_root: str | Path | None = None) -> StateHead | None:
    if "m" in _HEAD:
        return _HEAD["m"]
    _HEAD["m"] = None
    try:
        root = Path(weights_root or os.environ.get("RC_WEIGHTS_DIR") or "/weights")
        p = Path(os.environ.get("RC_STATEHEAD_PATH", "") or root / "perception" / "statehead.ts")
        if p.exists():
            _HEAD["m"] = StateHead(p)
    except Exception:  # noqa: BLE001  the classical path stays in charge when the head cannot load
        _HEAD["m"] = None
    return _HEAD["m"]


# ----------------------------------------------------------------------------------------------- fusion

def _tri(origins, dirs, w=None) -> tuple[np.ndarray, float]:
    A = np.zeros((3, 3))
    b = np.zeros(3)
    w = np.ones(len(origins)) if w is None else np.asarray(w, float)
    for o, d, wi in zip(origins, dirs, w):
        d = d / np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += wi * P
        b += wi * P @ o
    p = np.linalg.lstsq(A, b, rcond=None)[0]
    res = [float(np.linalg.norm((np.eye(3) - np.outer(d / np.linalg.norm(d), d / np.linalg.norm(d))) @ (p - o)))
           for o, d in zip(origins, dirs)]
    return p, max(res)


def _ray_res(p, o, d) -> float:
    d = d / np.linalg.norm(d)
    q = p - o
    return float(np.linalg.norm(q - (q @ d) * d))


def fuse_point(rays: list[tuple[np.ndarray, np.ndarray, float]], cut: float = 0.006) -> tuple[np.ndarray | None, int]:
    """rays: (origin, dir, weight). Centre vote: every pair of rays gives a candidate point; the candidate with the
    most rays within `cut` (ties: smallest weighted residual) wins and is re-triangulated from those rays."""
    if len(rays) < 2:
        return None, 0
    best = None
    for i in range(len(rays)):
        for j in range(i + 1, len(rays)):
            p, res = _tri([rays[i][0], rays[j][0]], [rays[i][1], rays[j][1]])
            if res > 2.5 * cut:
                continue
            inl = [k for k, (o, d, _w) in enumerate(rays) if _ray_res(p, o, d) <= cut]
            if len(inl) < 2:
                continue
            score = (len(inl), -sum(rays[k][2] * _ray_res(p, rays[k][0], rays[k][1]) for k in inl))
            if best is None or score > best[0]:
                best = (score, inl)
    if best is None:
        return None, 0
    inl = best[1]
    p, _ = _tri([rays[k][0] for k in inl], [rays[k][1] for k in inl], [rays[k][2] for k in inl])
    return p, len(inl)


def axis_from_lines(planes: list[tuple[np.ndarray, float]]) -> np.ndarray | None:
    """3D direction from 2D line directions in >= 2 views: each view gives the normal of the plane holding the
    camera centre and the image line; the axis is the null vector of the stacked normals."""
    if len(planes) < 2:
        return None
    N = np.stack([n * w for n, w in planes])
    _, sv, vt = np.linalg.svd(N)
    if sv[-2] < 1e-3:
        return None
    a = vt[-1]
    return a / np.linalg.norm(a)
