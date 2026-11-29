"""Model loading and CPU thread settings. Models are loaded once, before the frame loop."""
import os

import cv2
import onnxruntime as ort

from .detector import Detector
from .recognition import Embedder


def set_threads(num_threads):
    # Cap auto-threads to 4 to avoid contention across P/E cores and OpenCV/ORT thread pools.
    n = num_threads if num_threads > 0 else min(4, os.cpu_count() or 4)
    cv2.setNumThreads(n)
    return n


def _session(path, num_threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = num_threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])


def load_models(cfg):
    n = set_threads(cfg["num_threads"])
    det_session = _session(cfg["models"]["detector"], n)
    rec_session = _session(cfg["models"]["recognizer"], n)
    detector = Detector(cfg["models"]["detector"], cfg["det_input_size"], cfg["det_conf"], session=det_session)
    embedder = Embedder(rec_session)
    return detector, embedder
