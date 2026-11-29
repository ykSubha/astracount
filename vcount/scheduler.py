"""Confidence-aware adaptive detection scheduler and lightweight motion estimator."""
import cv2
import numpy as np


def _boxes_close(a, b, pad_ratio=0.35):
    """True when two boxes overlap or sit within `pad_ratio` of their size (crossing/occlusion risk)."""
    wa, ha = a[2] - a[0], a[3] - a[1]
    wb, hb = b[2] - b[0], b[3] - b[1]
    px = max(wa, wb) * pad_ratio
    py = max(ha, hb) * pad_ratio
    return not (a[2] + px < b[0] or b[2] + px < a[0] or a[3] + py < b[1] or b[3] + py < a[1])


def has_crowd_or_overlap(tracks):
    n = len(tracks)
    if n < 2:
        return False
    for i in range(n):
        bi = tracks[i].det.bbox
        for j in range(i + 1, n):
            if _boxes_close(bi, tracks[j].det.bbox):
                return True
    return False


class AdaptiveScheduler:
    """Dynamically adjusts YOLO detection interval based on motion, track state and identity confidence.

    Falls back strictly to fixed `detection_frame_skip` when `adaptive_scheduler` is False.
    """

    def __init__(self, cfg):
        self.enabled = bool(cfg.get("adaptive_scheduler", True))
        self.fixed_skip = max(1, int(cfg.get("detection_frame_skip", 2)))
        self.min_skip = max(1, int(cfg.get("min_detection_skip", self.fixed_skip)))
        self.stable_skip = max(self.min_skip, int(cfg.get("stable_detection_skip", 4)))
        self.max_skip = max(self.stable_skip, int(cfg.get("max_detection_skip", 6)))
        self.motion_wake_thresh = float(cfg.get("motion_wake_thresh", 0.018))
        self.high_motion_thresh = float(cfg.get("high_motion_thresh", 0.035))
        self.motion_pixel_diff = int(cfg.get("motion_pixel_diff", 14))
        self.mirror_mode = str(cfg.get("mirror_mode", "adaptive")).lower()
        self.mirror_motion_thresh = float(cfg.get("mirror_motion_thresh", 0.03))
        self.small_face_px = float(cfg.get("small_face_px", 72))
        self.confident_sim = float(cfg.get("match_threshold", 0.4)) + float(cfg.get("confident_sim_margin", 0.12))

        self.frame_idx = 0
        self.frames_since_det = 0
        self.target_skip = self.min_skip if self.enabled else self.fixed_skip
        self.regime = "init" if self.enabled else "fixed"
        self._prev_thumb = None
        self._ref_thumb = None
        self.last_motion = 0.0
        self.last_lost_t = -1e9
        self.had_tracks = False
        self._empty_det_streak = 0

    def estimate_motion(self, frame, has_tracks=False):
        """Return fraction of sampled pixels changing above noise floor (~0.04 ms on 4MP/4K)."""
        h, w = frame.shape[:2]
        step = max(1, min(h, w) // 90)
        # Green channel carries most luminance detail without paying for cvtColor on full-res frames.
        thumb = np.ascontiguousarray(frame[::step, ::step, 1])
        if self._prev_thumb is None or self._prev_thumb.shape != thumb.shape:
            self._prev_thumb = thumb
            self._ref_thumb = thumb
            self.last_motion = 1.0
            return 1.0
        # Compare against the last detection reference when empty so slow entrants still accumulate motion.
        ref = self._prev_thumb if has_tracks else self._ref_thumb
        diff = cv2.absdiff(thumb, ref)
        self._prev_thumb = thumb
        score = float(np.count_nonzero(diff >= self.motion_pixel_diff)) / float(diff.size)
        self.last_motion = score
        return score

    def should_detect(self, frame, tracks):
        """Return (run_detection: bool, reason: str, motion_score: float)."""
        self.frame_idx += 1
        if not self.enabled:
            run_det = (self.frame_idx - 1) % self.fixed_skip == 0
            return run_det, ("fixed" if run_det else "fixed_skip"), 0.0

        motion = self.estimate_motion(frame, has_tracks=bool(tracks))
        if self.frame_idx == 1:
            self.frames_since_det = 0
            self._ref_thumb = self._prev_thumb
            return True, "init", motion

        self.frames_since_det += 1
        if self.frames_since_det < self.min_skip:
            return False, "min_guard", motion

        # Motion wake-up: if the scene was calm/empty or relaxed and sudden motion appears, detect immediately.
        if self.target_skip > self.min_skip and motion >= self.motion_wake_thresh and not tracks:
            self.frames_since_det = 0
            self._ref_thumb = self._prev_thumb
            return True, "motion_wake", motion

        if self.frames_since_det >= self.target_skip:
            self.frames_since_det = 0
            self._ref_thumb = self._prev_thumb
            return True, self.regime, motion

        return False, "adaptive_skip", motion

    def should_try_mirror(self, tracks, removed, t, motion):
        """Decide whether to run a mirrored YOLO pass when primary detection returns empty."""
        if self.mirror_mode == "always":
            return True
        if self.mirror_mode == "never":
            return False
        # Run mirrored fallback if a track is active/recently lost, or periodically during strong motion.
        if tracks or removed or self.had_tracks or (t - self.last_lost_t) <= 1.0:
            return True
        self._empty_det_streak += 1
        if motion >= self.mirror_motion_thresh and (self._empty_det_streak % 3 == 1):
            return True
        return False

    def update_state(self, tracks, removed, t, motion):
        """Update next detection interval based on track confidence, size, crowding, and scene motion."""
        self.had_tracks = bool(tracks)
        if tracks:
            self._empty_det_streak = 0
        if removed:
            self.last_lost_t = t

        if not self.enabled:
            self.target_skip = self.fixed_skip
            self.regime = "fixed"
            return

        unidentified = any(tr.face_id is None for tr in tracks)
        uncertain = any(tr.uncertain or (tr.face_id is not None and tr.last_sim < self.confident_sim) for tr in tracks)
        small_track = any(tr.det.size < self.small_face_px for tr in tracks)
        crowded = has_crowd_or_overlap(tracks)
        recently_lost = bool(removed) or (t - self.last_lost_t <= 0.6)

        if unidentified or uncertain or small_track or crowded or recently_lost:
            self.target_skip = self.min_skip
            self.regime = "uncertain_or_new"
        elif tracks and motion >= self.high_motion_thresh:
            self.target_skip = self.min_skip
            self.regime = "active_motion"
        elif tracks:
            self.target_skip = self.stable_skip
            self.regime = "stable_tracks"
        elif motion < self.motion_wake_thresh:
            self.target_skip = self.max_skip
            self.regime = "calm_empty"
        else:
            self.target_skip = max(self.min_skip, min(self.stable_skip, self.max_skip))
            self.regime = "empty_motion"
