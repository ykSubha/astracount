"""Unit and integration tests for AstraCount components."""
import json
import sqlite3
import threading
import time
import urllib.parse
import urllib.request
from types import SimpleNamespace

import numpy as np

from dashboard import ReusableThreadingHTTPServer, collect_stats, make_handler
from vcount.detector import Detection
from vcount.recognition import Gallery
from vcount.scheduler import AdaptiveScheduler
from vcount.source import LiveSource
from vcount.store import Store
from vcount.tracker import Tracker
from vcount.visits import Event, Visits


def _det(x1, y1, x2, y2, score=0.9):
    kps = np.array([[x1 + 10, y1 + 10], [x2 - 10, y1 + 10], [(x1 + x2) / 2, (y1 + y2) / 2],
                    [x1 + 12, y2 - 10], [x2 - 12, y2 - 10]], dtype=np.float32)
    return Detection(np.array([x1, y1, x2, y2], dtype=np.float32), score, kps)


def test_gallery_bounded_capacity():
    g = Gallery(threshold=0.4, max_per_id=4)
    for i in range(10):
        v = np.zeros(512, dtype=np.float32)
        v[i % 10] = 1.0
        g.add(1, v)
    assert len(g.embs[1]) == 4
    # Registration embedding at index 0 must be preserved.
    assert g.embs[1][0][0] == 1.0


def test_tracker_velocity_prediction_prevents_small_fast_track_drop():
    trk = Tracker(max_age_s=1.0, iou_threshold=0.3)
    # 40x40 small face moving 150 px/s rightwards
    _, new, _ = trk.update([_det(100, 100, 140, 140)], 0.0)
    tid = new[0].track_id
    matched, new2, _ = trk.update([_det(112, 100, 152, 140)], 0.08)
    assert len(matched) == 1 and matched[0].track_id == tid and not new2
    # Over 0.24s (36 px shift -> 90% of box width!), raw IoU would be < 0.05, velocity prediction keeps track.
    matched3, new3, _ = trk.update([_det(148, 100, 188, 140)], 0.32)
    assert len(matched3) == 1 and matched3[0].track_id == tid and not new3


def test_scheduler_fixed_fallback_and_adaptive_bounds():
    fixed = AdaptiveScheduler({"adaptive_scheduler": False, "detection_frame_skip": 3})
    frame = np.zeros((180, 320, 3), dtype=np.uint8)
    assert [fixed.should_detect(frame, [])[0] for _ in range(7)] == [True, False, False, True, False, False, True]

    adap = AdaptiveScheduler({
        "adaptive_scheduler": True,
        "detection_frame_skip": 2,
        "min_detection_skip": 2,
        "stable_detection_skip": 4,
        "max_detection_skip": 6,
        "motion_wake_thresh": 0.02,
    })
    run0, _, _ = adap.should_detect(frame, [])
    assert run0 is True
    adap.update_state([], [], 0.0, 0.0)
    assert adap.target_skip == 6
    # Calm static frames must still trigger detection by max_detection_skip=6.
    decisions = [adap.should_detect(frame, [])[0] for _ in range(6)]
    assert decisions == [False, False, False, False, False, True]

    # Sudden motion wakes scheduler immediately at min_detection_skip=2.
    adap.update_state([], [], 0.24, 0.0)
    moved = frame.copy()
    moved[20:160, 40:280, :] = 220
    assert adap.should_detect(frame, [])[0] is False  # min_guard
    run_wake, reason, _ = adap.should_detect(moved, [])
    assert run_wake is True and reason == "motion_wake"


def test_visits_entry_and_exit_lifecycle():
    visits = Visits(exit_grace_s=2.0)
    crop = np.zeros((32, 32, 3), dtype=np.uint8)
    b = np.array([10, 10, 50, 50], dtype=np.float32)
    e1 = visits.seen(1, 1.5, b, crop, 1.0, b, crop)
    assert e1 is not None and e1.event == "entry" and e1.video_time_s == 1.0
    assert visits.seen(1, 2.0, b, crop, 1.0, b, crop) is None
    assert visits.expire(3.9) == []
    exits = visits.expire(4.1)
    assert len(exits) == 1 and exits[0].event == "exit" and exits[0].video_time_s == 2.0


def test_store_crash_reconciliation_and_dashboard_stats(tmp_path):
    store = Store(tmp_path)
    emb = np.ones(512, dtype=np.float32) / np.sqrt(512)
    fid = store.add_face(emb, 1.0)
    crop = np.full((48, 48, 3), 120, dtype=np.uint8)
    ev = Event(fid, "entry", 1.25, np.array([10, 20, 60, 70]), crop)
    store.add_event(ev)
    store.flush()
    store.close()

    # Simulate crash truncation of events.jsonl before restart.
    jsonl_path = tmp_path / "events.jsonl"
    jsonl_path.write_text('{"face_id": 1, "torn": ', encoding="utf-8")
    log_path = tmp_path / "events.log"
    log_path.write_text("", encoding="utf-8")

    reopened = Store(tmp_path)
    reopened.close()

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1 and lines[0]["face_id"] == fid and lines[0]["event"] == "entry"
    assert (tmp_path / lines[0]["crop"]).is_file()
    assert f"crop={lines[0]['crop']}" in log_path.read_text(encoding="utf-8")

    stats = collect_stats(tmp_path)
    assert stats["unique_visitors"] == 1 and stats["active_visitors"] == 1 and stats["entries"] == 1
    assert len(stats["visitors"]) == 1 and stats["visitors"][0]["active"] is True

    srv = ReusableThreadingHTTPServer(("127.0.0.1", 0), make_handler(tmp_path))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
            assert r.status == 200 and b"AstraCount" in r.read()
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/stats", timeout=2) as r:
            data = json.loads(r.read().decode("utf-8"))
            assert data["unique_visitors"] == 1 and len(data["recent_events"]) == 1
        crop_rel = urllib.parse.quote(lines[0]["crop"]) if hasattr(urllib, "parse") else lines[0]["crop"]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/crop?path={crop_rel}", timeout=2) as r:
            assert r.status == 200 and r.headers.get("Content-Type") == "image/jpeg"
    finally:
        srv.shutdown()
        srv.server_close()


def test_live_source_rtsp_reconnect_and_monotonic_pts():
    """Verifies LiveSource handles stream drops, reconnects, and keeps video_time_s increasing."""
    calls = {"n": 0}

    class FakeCap:
        def __init__(self, frames):
            self.frames = list(frames)
            self.pts = 0.0

        def read(self):
            if not self.frames:
                return False, None
            self.pts = self.frames.pop(0)
            return True, np.zeros((64, 64, 3), dtype=np.uint8)

        def get(self, _prop):
            return self.pts

        def release(self):
            pass

    def fake_open(_url):
        calls["n"] += 1
        if calls["n"] == 1:
            return FakeCap([1000.0, 1040.0])  # drops after 2 frames
        return FakeCap([500.0, 540.0])  # reconnects with reset PTS

    src = LiveSource("rtsp://mock/stream", open_capture=fake_open, reconnect_s=0.02)
    times = []
    deadline = time.monotonic() + 2.0
    while len(times) < 4 and time.monotonic() < deadline:
        item = src.read(timeout=0.1)
        if item is not None:
            times.append(item[1])
    src.close()
    assert len(times) == 4
    assert all(b > a for a, b in zip(times, times[1:]))
    assert calls["n"] >= 2
