"""Lightweight per-stage performance intelligence profiler."""
from collections import Counter
import time


class PipelineProfiler:
    """Accumulates per-stage timings and AstraCount scheduling/reuse telemetry."""

    def __init__(self):
        self.stage_s = {
            "motion": 0.0,
            "detect": 0.0,
            "mirror": 0.0,
            "track": 0.0,
            "align_quality": 0.0,
            "embed": 0.0,
            "store": 0.0,
        }
        self.det_cycles = 0
        self.skipped_frames = 0
        self.mirror_runs = 0
        self.mirror_skipped = 0
        self.embed_runs = 0
        self.embed_reused = 0
        self.regimes = Counter()

    def record(self, stage, dt):
        self.stage_s[stage] = self.stage_s.get(stage, 0.0) + dt

    def summary(self, wall_s):
        total_frames = self.det_cycles + self.skipped_frames
        total_embed_checks = self.embed_runs + self.embed_reused
        return {
            "det_cycles": self.det_cycles,
            "skipped_frames": self.skipped_frames,
            "det_skip_pct": round(100.0 * self.skipped_frames / max(1, total_frames), 1),
            "mirror_runs": self.mirror_runs,
            "mirror_skipped": self.mirror_skipped,
            "embed_runs": self.embed_runs,
            "embed_reused": self.embed_reused,
            "embed_reuse_pct": round(100.0 * self.embed_reused / max(1, total_embed_checks), 1),
            "stage_ms_total": {k: round(v * 1000.0, 2) for k, v in self.stage_s.items()},
            "stage_pct_of_wall": {
                k: round(100.0 * v / max(1e-9, wall_s), 1) for k, v in self.stage_s.items()
            },
            "regimes": dict(self.regimes),
        }
