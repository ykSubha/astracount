"""IoU tracker run on detection cycles. Track lifetime is in seconds of video time."""
from dataclasses import dataclass
from itertools import count

import numpy as np


def iou(a, b):
    """IoU matrix between box arrays a (N, 4) and b (M, 4)."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


@dataclass(eq=False)
class Track:
    track_id: int
    det: object  # latest Detection
    first_t: float
    last_t: float
    first_bbox: np.ndarray
    face_id: int = None
    first_crop: np.ndarray = None
    last_rec_t: float = -1e9
    rec_hits: int = 0
    last_sim: float = 0.0
    last_rec_area: float = 0.0
    uncertain: bool = False
    vx: float = 0.0
    vy: float = 0.0


class Tracker:
    def __init__(self, max_age_s, iou_threshold=0.3):
        self.max_age_s = max_age_s
        self.iou_threshold = iou_threshold
        self.tracks = []
        self._ids = count(1)

    @staticmethod
    def _predicted_bbox(tr, t):
        dt = min(max(0.0, t - tr.last_t), 0.35)
        if dt <= 0.0 or (tr.vx == 0.0 and tr.vy == 0.0):
            return tr.det.bbox
        dx, dy = tr.vx * dt, tr.vy * dt
        b = tr.det.bbox
        return np.array([b[0] + dx, b[1] + dy, b[2] + dx, b[3] + dy], dtype=np.float32)

    def update(self, dets, t):
        """Associate detections with tracks using velocity-predicted IoU. Returns (matched, new, removed)."""
        matched, used = [], set()
        if self.tracks and dets:
            pred_boxes = [self._predicted_bbox(tr, t) for tr in self.tracks]
            m = iou(pred_boxes, [d.bbox for d in dets])
            for ti, di in sorted(np.argwhere(m >= self.iou_threshold), key=lambda p: -m[p[0], p[1]]):
                tr = self.tracks[ti]
                if di in used or tr in matched:
                    continue
                dt = t - tr.last_t
                if dt > 1e-3:
                    old_cx = 0.5 * (tr.det.bbox[0] + tr.det.bbox[2])
                    old_cy = 0.5 * (tr.det.bbox[1] + tr.det.bbox[3])
                    new_cx = 0.5 * (dets[di].bbox[0] + dets[di].bbox[2])
                    new_cy = 0.5 * (dets[di].bbox[1] + dets[di].bbox[3])
                    inst_vx, inst_vy = (new_cx - old_cx) / dt, (new_cy - old_cy) / dt
                    # Smooth velocity estimate to handle detection jitter on small boxes.
                    alpha = 0.6 if (tr.vx != 0.0 or tr.vy != 0.0) else 1.0
                    tr.vx = (1.0 - alpha) * tr.vx + alpha * inst_vx
                    tr.vy = (1.0 - alpha) * tr.vy + alpha * inst_vy
                tr.det, tr.last_t = dets[di], t
                matched.append(tr)
                used.add(di)

        new = [Track(next(self._ids), d, t, t, d.bbox.copy()) for i, d in enumerate(dets) if i not in used]
        removed = [tr for tr in self.tracks if tr not in matched and t - tr.last_t > self.max_age_s]
        self.tracks = [tr for tr in self.tracks if tr not in removed] + new
        return matched, new, removed
