"""YOLOv8n-face detector: boxes, scores and 5 landmarks (eyes, nose, mouth corners)."""
from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

REG_MAX = 16
STRIDES = (8, 16, 32)


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] float, source-frame pixels
    score: float
    kps: np.ndarray  # (5, 2): left eye, right eye, nose, left mouth, right mouth (image left/right)

    @property
    def size(self):
        return min(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1])


class Detector:
    def __init__(self, model_path, input_size, conf, nms_iou=0.45, session=None):
        if input_size % 32:
            raise ValueError("det_input_size must be a multiple of 32")
        self.model_path = model_path
        self.size = input_size
        self.conf = conf
        self.nms_iou = nms_iou
        if session is None:
            so = ort.SessionOptions()
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.session = session
        self.input_name = self.session.get_inputs()[0].name
        # Precompute logit threshold so exp() only runs on candidate detections.
        c = min(max(float(conf), 1e-6), 1.0 - 1e-6)
        self.logit_thresh = float(np.log(c / (1.0 - c)))
        self._dfl_bins = np.arange(REG_MAX, dtype=np.float32)
        self._canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        self._last_rw_rh = None
        # The exported network has a fixed det_input_size x det_input_size input, so the anchor grids are
        # fixed too and are built once here.
        self.anchors = {}
        for s in STRIDES:
            n = input_size // s
            ys, xs = np.mgrid[0:n, 0:n]
            self.anchors[s] = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32) + 0.5

    def _resize(self, frame):
        h, w = frame.shape[:2]
        scale = self.size / max(h, w)
        # INTER_AREA averages every source pixel; plain bilinear skips most of them at a 4x shrink and
        # aliases fine detail, which costs the detector its smallest faces.
        resized = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        return resized, scale, h, w

    def _run_resized(self, resized, scale, h, w):
        rh, rw = resized.shape[:2]
        if self._last_rw_rh != (rw, rh):
            self._canvas.fill(114)
            self._last_rw_rh = (rw, rh)
        self._canvas[:rh, :rw] = resized
        # YOLO models are trained on RGB; swapRB converts the BGR frame.
        blob = cv2.dnn.blobFromImage(self._canvas, 1 / 255.0, swapRB=True)
        outputs = self.session.run(None, {self.input_name: blob})

        boxes, scores, kpss = [], [], []
        for out in outputs:
            stride = self.size // out.shape[2]
            p = out[0].reshape(out.shape[1], -1).T  # (cells, 64 + 1 + 15)
            logits = p[:, 4 * REG_MAX]
            keep = logits >= self.logit_thresh
            if not keep.any():
                continue
            p, anchor = p[keep], self.anchors[stride][keep]
            score = 1.0 / (1.0 + np.exp(-logits[keep]))
            dfl = p[:, : 4 * REG_MAX].reshape(-1, 4, REG_MAX)
            dfl = np.exp(dfl - dfl.max(axis=2, keepdims=True))
            dist = (dfl / dfl.sum(axis=2, keepdims=True)) @ self._dfl_bins
            box = np.concatenate([anchor - dist[:, :2], anchor + dist[:, 2:]], axis=1) * stride
            kps = p[:, 4 * REG_MAX + 1 :].reshape(-1, 5, 3)[:, :, :2]
            kps = (kps * 2.0 + (anchor[:, None, :] - 0.5)) * stride
            boxes.append(box)
            scores.append(score)
            kpss.append(kps)
        if not boxes:
            return []

        boxes = np.concatenate(boxes) / scale
        scores = np.concatenate(scores)
        kpss = np.concatenate(kpss) / scale
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        xywh = np.concatenate([boxes[:, :2], boxes[:, 2:] - boxes[:, :2]], axis=1)
        idx = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), self.conf, self.nms_iou)
        if len(idx) == 0:
            return []
        return [Detection(boxes[i], float(scores[i]), kpss[i]) for i in np.array(idx).ravel()]

    def detect(self, frame):
        resized, scale, h, w = self._resize(frame)
        return self._run_resized(resized, scale, h, w)

    def detect_with_resized(self, frame):
        """Run detection and also return resized buffer so mirrored fallback avoids resizing 4K again."""
        resized, scale, h, w = self._resize(frame)
        return self._run_resized(resized, scale, h, w), (resized, scale, h, w)

    def detect_mirrored_from_resized(self, resized_info):
        resized, scale, h, w = resized_info
        return self._run_resized(np.ascontiguousarray(resized[:, ::-1]), scale, h, w)
