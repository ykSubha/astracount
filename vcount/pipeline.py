"""Per-frame processing: adaptive detect -> track -> smart recognise/register -> entry/exit events."""
import json
import os
import queue
import threading
import time

import numpy as np

from .align import align_face, face_quality, pre_quality
from .detector import Detection
from .profiler import PipelineProfiler
from .recognition import Gallery
from .scheduler import AdaptiveScheduler, has_crowd_or_overlap
from .tracker import Tracker
from .visits import Visits


def crop_face(frame, bbox, margin=0.25):
    x1, y1, x2, y2 = bbox
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    x2, y2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    return frame[y1:y2, x1:x2].copy()


def unmirror(dets, width):
    """Detections found on a horizontally flipped frame, in the original frame's coordinates."""
    out = []
    for d in dets:
        x1, y1, x2, y2 = d.bbox
        kps = d.kps[[1, 0, 2, 4, 3]].copy()  # left and right swap in a mirror image
        kps[:, 0] = width - kps[:, 0]
        out.append(Detection(np.array([width - x2, y1, width - x1, y2], np.float32), d.score, kps))
    return out


class Pipeline:
    def __init__(self, cfg, detector, embedder, store):
        self.detector = detector
        self.embedder = embedder
        self.store = store
        self.log = store.log
        self.skip = max(1, int(cfg["detection_frame_skip"]))
        self.min_face_px = cfg["min_face_px"]
        self.registration_min_quality = cfg["registration_min_quality"]
        self.save_debug_frames = bool(cfg.get("save_debug_frames", False))
        self.prefetch_frames = max(1, int(cfg.get("prefetch_frames", 4)))
        self.embedding_reuse = bool(cfg.get("embedding_reuse", True))
        self.embed_refresh_s = float(cfg.get("embed_refresh_s", 1.0))
        self.embed_confirm_hits = max(1, int(cfg.get("embed_confirm_hits", 2)))
        self.embed_min_det_score = float(cfg.get("embed_min_det_score", 0.62))
        self.confident_sim = float(cfg["match_threshold"]) + float(cfg.get("confident_sim_margin", 0.12))

        self.gallery = Gallery(cfg["match_threshold"])
        for face_id, emb in store.load_faces():
            self.gallery.add(face_id, emb)
        self.tracker = Tracker(cfg["track_max_age_s"])
        self.visits = Visits(cfg["exit_grace_s"])
        self.scheduler = AdaptiveScheduler(cfg)
        self.profiler = PipelineProfiler()
        self.frame_idx = 0
        self.log.info(
            "start: %d known faces (adaptive=%s, embed_reuse=%s, mirror=%s)",
            len(self.gallery.embs),
            self.scheduler.enabled,
            self.embedding_reuse,
            self.scheduler.mirror_mode,
        )

    @staticmethod
    def _bbox_area(bbox):
        return float(max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1]))

    def _should_refresh_embedding(self, tr, t, crowded):
        if not self.embedding_reuse or tr.face_id is None:
            return True
        if tr.rec_hits < self.embed_confirm_hits or tr.uncertain or crowded:
            return True
        if (t - tr.last_rec_t) >= self.embed_refresh_s:
            return True
        if tr.det.score < self.embed_min_det_score:
            return True
        area = self._bbox_area(tr.det.bbox)
        if tr.last_rec_area > 0 and abs(area - tr.last_rec_area) / tr.last_rec_area > 0.35:
            return True
        return False

    def process(self, frame, t):
        self.frame_idx += 1
        t0 = time.perf_counter()
        run_det, reason, motion = self.scheduler.should_detect(frame, self.tracker.tracks)
        self.profiler.record("motion", time.perf_counter() - t0)
        self.profiler.regimes[reason] += 1

        if not run_det:
            self.profiler.skipped_frames += 1
            if self.visits.open:
                t_st = time.perf_counter()
                expired = self.visits.expire(t)
                if expired:
                    for ev in expired:
                        self.store.add_event(ev)
                        if self.save_debug_frames:
                            self.store.save_frame(frame, ev)
                    self.store.flush()
                self.profiler.record("store", time.perf_counter() - t_st)
            return

        self.profiler.det_cycles += 1
        t_det = time.perf_counter()
        dets, resized_info = self.detector.detect_with_resized(frame)
        self.profiler.record("detect", time.perf_counter() - t_det)

        if not dets:
            if self.scheduler.should_try_mirror(self.tracker.tracks, (), t, motion):
                self.profiler.mirror_runs += 1
                t_mir = time.perf_counter()
                dets = unmirror(self.detector.detect_mirrored_from_resized(resized_info), frame.shape[1])
                self.profiler.record("mirror", time.perf_counter() - t_mir)
            else:
                self.profiler.mirror_skipped += 1

        dets = [d for d in dets if d.size >= self.min_face_px]

        t_trk = time.perf_counter()
        matched, new, removed = self.tracker.update(dets, t)
        self.profiler.record("track", time.perf_counter() - t_trk)

        for tr in new:
            tr.first_crop = crop_face(frame, tr.det.bbox)
            self.log.info("t=%.2f tracking start track=%d bbox=%s", t, tr.track_id, tr.det.bbox.astype(int).tolist())
        for tr in removed:
            self.log.info("t=%.2f tracking lost track=%d face_id=%s", t, tr.track_id, tr.face_id)

        crowded = has_crowd_or_overlap(self.tracker.tracks)
        for tr in matched + new:
            if self._should_refresh_embedding(tr, t, crowded):
                self._recognise(tr, frame, t)
            else:
                self.profiler.embed_reused += 1
            if tr.face_id is None:
                continue
            t_st = time.perf_counter()
            ev = self.visits.seen(
                tr.face_id, t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox), tr.first_t, tr.first_bbox, tr.first_crop
            )
            if ev:
                self.store.add_event(ev)
                if self.save_debug_frames:
                    self.store.save_frame(frame, ev)
            self.profiler.record("store", time.perf_counter() - t_st)

        t_st = time.perf_counter()
        for ev in self.visits.expire(t):
            self.store.add_event(ev)
            if self.save_debug_frames:
                self.store.save_frame(frame, ev)
        self.store.flush()
        self.profiler.record("store", time.perf_counter() - t_st)

        self.scheduler.update_state(self.tracker.tracks, removed, t, motion)

    def _recognise(self, tr, frame, t):
        t_aq = time.perf_counter()
        if pre_quality(tr.det) < self.registration_min_quality:
            self.profiler.record("align_quality", time.perf_counter() - t_aq)
            return  # small, low-score or side-on: skip warp and Laplacian
        aligned = align_face(frame, tr.det)
        quality = face_quality(tr.det, aligned)
        self.profiler.record("align_quality", time.perf_counter() - t_aq)
        if quality < self.registration_min_quality:
            return  # blurry, small or side-on: wait for a better crop

        self.profiler.embed_runs += 1
        t_rec = time.perf_counter()
        emb = self.embedder.embed(aligned)
        best_id, sim = self.gallery.match(emb)
        self.profiler.record("embed", time.perf_counter() - t_rec)
        self.log.info("t=%.2f embedding track=%d quality=%.2f best=%s sim=%.3f", t, tr.track_id, quality, best_id, sim)

        tr.last_rec_t = t
        tr.last_rec_area = self._bbox_area(tr.det.bbox)
        tr.last_sim = sim

        if tr.face_id is None:
            if best_id is not None:
                tr.face_id = best_id
                tr.rec_hits = 1
                tr.uncertain = sim < self.confident_sim
                self.log.info("t=%.2f recognition track=%d face_id=%d sim=%.3f", t, tr.track_id, best_id, sim)
            else:
                tr.face_id = self.store.add_face(emb, t)
                self.gallery.add(tr.face_id, emb)
                tr.rec_hits = 1
                tr.last_sim = 1.0
                tr.uncertain = False
                self.log.info("t=%.2f registration face_id=%d track=%d quality=%.2f", t, tr.face_id, tr.track_id, quality)
            return

        own = self.gallery.similarity(tr.face_id, emb)
        tr.last_sim = own
        if best_id is not None and best_id != tr.face_id and own < self.gallery.threshold:
            # The tracker followed the wrong face (people crossing): switch identity from here on.
            self.log.info("t=%.2f recognition track=%d face_id=%d->%d sim=%.3f", t, tr.track_id, tr.face_id, best_id, sim)
            tr.face_id = best_id
            tr.rec_hits = 1
            tr.last_sim = sim
            tr.uncertain = sim < self.confident_sim
            tr.first_t, tr.first_bbox, tr.first_crop = t, tr.det.bbox.copy(), crop_face(frame, tr.det.bbox)
        elif own >= self.gallery.threshold:
            tr.rec_hits += 1
            tr.uncertain = own < self.confident_sim
            if len(self.gallery.embs.get(tr.face_id, ())) < self.gallery.max_per_id or own < 0.78:
                self.gallery.add(tr.face_id, emb)
        else:
            tr.uncertain = True

    def finish(self):
        """End of a file: close every open visit."""
        for ev in self.visits.close_all():
            self.store.add_event(ev)
        self.store.flush()


PREFETCH_FRAMES = 4  # small bounded buffer so decoder stays ahead without hoarding 4K frames in RAM
END = object()


class Prefetcher:
    """Reads the source on a background thread, up to `depth` frames ahead of the frame loop."""

    def __init__(self, source, depth=PREFETCH_FRAMES):
        self.source = source
        self.queue = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self):
        while not self._stop.is_set():
            item = self.source.read(timeout=0.5)
            if item is None and self.source.ended:
                item = END
            while not self._stop.is_set():
                try:
                    self.queue.put(item, timeout=0.5)
                    break
                except queue.Full:
                    pass
            if item is END:
                return

    def get(self, timeout=0.5):
        """Next (frame, video_time_s, read_time), END after the last frame, or None if nothing came in time."""
        try:
            return self.queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self):
        self._stop.set()
        self._thread.join(timeout=5)


def run(pipeline, source, stop):
    """Frame loop. Returns the metrics.json dict."""
    latencies, done = [], []  # per frame: read-to-finished in ms, finish time in s since start
    depth = getattr(pipeline, "prefetch_frames", PREFETCH_FRAMES)
    frames = Prefetcher(source, depth=depth)
    ended = False
    start = time.perf_counter()
    last_live = start
    out_dir = getattr(getattr(pipeline, "store", None), "out", None)
    live_path = out_dir / "live_status.json" if out_dir is not None else None
    try:
        while not stop.is_set():
            item = frames.get()
            if item is END:
                ended = True
                break
            if item is None:
                continue
            frame, video_t, read_t = item
            pipeline.process(frame, video_t)
            now = time.perf_counter()
            latencies.append((now - read_t) * 1000.0)
            elapsed = now - start
            done.append(elapsed)
            if live_path is not None and (now - last_live) >= 1.0:
                last_live = now
                try:
                    snap = {
                        "running": True,
                        "frames_read": source.frames_read,
                        "frames_processed": len(latencies),
                        "wall_s": round(elapsed, 2),
                        "fps": round(len(latencies) / elapsed, 2) if elapsed > 0 else 0.0,
                        "latency_ms_p50": round(float(np.median(latencies[-50:])), 1),
                        "active_tracks": len(pipeline.tracker.tracks),
                        "open_visits": len(pipeline.visits.open),
                        "regime": pipeline.scheduler.regime,
                        "astracount": pipeline.profiler.summary(elapsed),
                    }
                    tmp = out_dir / "live_status.json.tmp"
                    tmp.write_text(json.dumps(snap), encoding="utf-8")
                    os.replace(tmp, live_path)
                except OSError:
                    pass
    finally:
        frames.close()
        if live_path is not None:
            try:
                live_path.unlink(missing_ok=True)
            except OSError:
                pass
    wall = time.perf_counter() - start
    if ended:
        pipeline.finish()

    lat = np.array(latencies) if latencies else np.zeros(1)
    return {
        "frames_read": source.frames_read,
        "frames_processed": len(latencies),
        "wall_s": round(wall, 2),
        "fps": round(len(latencies) / wall, 2) if wall > 0 else 0.0,
        "latency_ms_p50": round(float(np.percentile(lat, 50)), 1),
        "latency_ms_p95": round(float(np.percentile(lat, 95)), 1),
        "latency_ms_max": round(float(lat.max()), 1),
        "fps_by_tenth": fps_by_tenth(done),
        "astracount": pipeline.profiler.summary(wall),
    }


def fps_by_tenth(done):
    """Throughput over each tenth of the run (equal frame counts): shows a pipeline that slows down as it runs."""
    if len(done) < 20:
        return []
    edges = np.linspace(0, len(done), 11).astype(int)
    t = np.concatenate([[0.0], done])
    return [round(float((b - a) / max(t[b] - t[a], 1e-9)), 2) for a, b in zip(edges[:-1], edges[1:])]
