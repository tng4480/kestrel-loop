# Vendored from rc/seatcheck/model.py by tools/build_teacher_submission.py --sync. Do not edit here.
"""seatcheck_v1 model side (judge-safe: numpy, cv2, torch only; no engine, no network).

The crop geometry here is shared by the data generator and the runtime, so a training crop and a judge-time crop
of the same scene are the same pixels:

    box = crop_box(cam, centre_world, window_half(kind))       # square pixel box around the projected seat
    x = crop_img(wrist_rgb, box, 128)                          # 128x128 RGB
    sc = SeatChecker.load(weights_dir)                         # seatcheck.pt + seatcheck.json
    p = sc.predict(x, kind)                                    # (p_seated, p_near_miss, p_empty)

`cam` is any pinhole camera with MuJoCo conventions (x right, y up, looks along -z): a dict {"T": 4x4 world pose,
"fovy", "w", "h"} or an object with .pos, .mat, .fovy_deg, .width, .height (vlm_local.classical.vision.Camera).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

# seat kinds (one-hot input): a bolt into a bore, a washer flat over a bore, a nut into a hex pocket, the tray,
# a washer on a standing bolt (no VERIFY look today: kept for the schema)
KINDS = ("hole_bolt", "hole_washer", "pocket", "tray", "onbolt")
NEAR_MISS_M = 0.025          # near-miss: the goal part's origin within this (xy) of its seated pose
INPUT_PX = 128
STORE_PX = 192               # stored crops cover 1.5x the model window (train-time jitter / scale)


def seat_kind(seat_kind_str: str, shape: str, has_seat: bool = True) -> str:
    if not has_seat:
        return "onbolt"
    if seat_kind_str in ("tray",):
        return "tray"
    if seat_kind_str in ("hex_pocket", "pocket"):
        return "pocket"
    return "hole_washer" if shape == "washer" else "hole_bolt"


def window_half(kind: str) -> float:
    """Half side (m, in the seat plane) of the square the model sees: the tray is big, everything else ~12 cm."""
    return 0.13 if kind == "tray" else 0.06


def _cam_parts(cam):
    if isinstance(cam, dict):
        T = np.asarray(cam["T"], float)
        return T[:3, 3], T[:3, :3], float(cam["fovy"]), int(cam["w"]), int(cam["h"])
    return (np.asarray(cam.pos, float), np.asarray(cam.mat, float), float(cam.fovy_deg), int(cam.width),
            int(cam.height))


def project(cam, pts) -> tuple[np.ndarray, np.ndarray]:
    pos, R, fovy, w, h = _cam_parts(cam)
    pc = (np.atleast_2d(np.asarray(pts, float)) - pos) @ R
    z = -pc[:, 2]
    f = 0.5 * h / math.tan(math.radians(fovy) / 2)
    zs = np.maximum(z, 1e-6)
    return np.stack([w / 2 + f * pc[:, 0] / zs, h / 2 - f * pc[:, 1] / zs], 1), z


def crop_box(cam, centre, half_m: float) -> tuple[float, float, float, float] | None:
    """Square pixel box (x0, y0, x1, y1) centred on the projected `centre`, its half side the projection of `half_m`
    at the centre's depth. None when the centre is behind the camera or off the image by more than a half side."""
    pos, R, fovy, w, h = _cam_parts(cam)
    uv, z = project(cam, centre)
    if z[0] < 0.03:
        return None
    f = 0.5 * h / math.tan(math.radians(fovy) / 2)
    r = half_m * f / z[0]
    u, v = uv[0]
    if u < -r or v < -r or u > w + r or v > h + r:
        return None
    return (float(u - r), float(v - r), float(u + r), float(v + r))


def crop_img(img: np.ndarray, box, out_px: int) -> np.ndarray | None:
    """The box's pixels (zero padded outside the image), resized to out_px (area filter when shrinking)."""
    import cv2
    if box is None:
        return None
    x0, y0, x1, y1 = box
    side = x1 - x0
    if side < 8:
        return None
    s = out_px / side
    M = np.array([[s, 0, -x0 * s], [0, s, -y0 * s]], np.float32)
    if s >= 1.0:
        return cv2.warpAffine(img, M, (out_px, out_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    # shrink: integer-pad + slice, then INTER_AREA (no aliasing of thin rims)
    xi0, yi0 = int(math.floor(x0)), int(math.floor(y0))
    n = int(math.ceil(side)) + 1
    H, W = img.shape[:2]
    pad = max(0, -xi0, -yi0, xi0 + n - W, yi0 + n - H)
    src = np.pad(img, ((pad, pad), (pad, pad), (0, 0))) if pad else img
    sub = src[yi0 + pad:yi0 + pad + n, xi0 + pad:xi0 + pad + n]
    sub = cv2.resize(sub, (max(1, round(n * s)), max(1, round(n * s))), interpolation=cv2.INTER_AREA)
    # sub-pixel offset left after the integer slice
    fx, fy = (x0 - xi0) * s, (y0 - yi0) * s
    M2 = np.array([[1, 0, -fx], [0, 1, -fy]], np.float32)
    return cv2.warpAffine(sub, M2, (out_px, out_px), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)


# ---------------------------------------------------------------------- network
def build_net(n_kinds: int = len(KINDS), width: int = 32):
    """A small ResNet (4 stages, ~1.2 M params) on 128x128 RGB, the seat kind one-hot joined before the head."""
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.sk = None if stride == 1 and cin == cout else nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

        def forward(self, x):
            y = torch.relu(self.b1(self.c1(x)))
            y = self.b2(self.c2(y))
            return torch.relu(y + (x if self.sk is None else self.sk(x)))

    class SeatNet(nn.Module):
        def __init__(self):
            super().__init__()
            w = width
            self.stem = nn.Sequential(nn.Conv2d(3, w, 5, 2, 2, bias=False), nn.BatchNorm2d(w), nn.ReLU())
            self.body = nn.Sequential(Block(w, w, 2), Block(w, 2 * w, 2), Block(2 * w, 4 * w, 2),
                                      Block(4 * w, 8 * w, 2), Block(8 * w, 8 * w, 1))
            self.head = nn.Sequential(nn.Linear(8 * w + n_kinds, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 3))

        def forward(self, x, kind_onehot):
            f = self.body(self.stem(x)).mean((2, 3))
            return self.head(torch.cat([f, kind_onehot], 1))

    return SeatNet()


MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def to_tensor(crops: np.ndarray):
    """N x H x W x 3 uint8 -> N x 3 x H x W float tensor (ImageNet-normalised)."""
    import torch
    x = (np.asarray(crops, np.float32) - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def onehot(kinds) -> "object":
    import torch
    out = torch.zeros(len(kinds), len(KINDS))
    for i, k in enumerate(kinds):
        out[i, KINDS.index(k)] = 1.0
    return out


class SeatChecker:
    """CPU inference: one crop (or a batch) -> class probabilities (seated, near_miss, empty)."""

    def __init__(self, net, meta: dict):
        self.net = net.eval()
        self.meta = meta
        self.input_px = int(meta.get("input_px", INPUT_PX))

    @classmethod
    def load(cls, path: str | Path) -> "SeatChecker":
        import torch
        p = Path(path)
        wfile = p / "seatcheck.pt" if p.is_dir() else p
        meta = json.loads((wfile.parent / "seatcheck.json").read_text()) if (wfile.parent / "seatcheck.json").is_file() else {}
        net = build_net(width=int(meta.get("width", 32)))
        net.load_state_dict(torch.load(wfile, map_location="cpu", weights_only=True))
        return cls(net, meta)

    def predict(self, crop: np.ndarray, kind: str) -> np.ndarray:
        return self.predict_batch(crop[None], [kind])[0]

    def predict_batch(self, crops: np.ndarray, kinds) -> np.ndarray:
        import torch
        with torch.inference_mode():
            logits = self.net(to_tensor(crops), onehot(kinds))
            return torch.softmax(logits, 1).numpy()

    def check(self, wrist_rgb: np.ndarray, cam, centre_world, kind: str) -> np.ndarray | None:
        """Crop the wrist frame around the seat and classify it; None when the seat is not in view."""
        box = crop_box(cam, centre_world, window_half(kind))
        x = crop_img(wrist_rgb, box, self.input_px)
        if x is None:
            return None
        return self.predict(x, kind)
