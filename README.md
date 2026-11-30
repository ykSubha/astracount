# AstraCount (Visitor Counter)

Optimised CPU-only unique visitor counter built on top of the Katomaran Visitor Counter starter repo. It preserves the original YOLOv8n-face (`yolov8n-face.onnx`) and InsightFace ArcFace (`w600k_mbf.onnx`) weights, CLI commands (`run.py`, `eval.py`), and `events.jsonl` / `visitors.db` / crop output schemas.

## Demo Video

- Walkthrough & Live Scorecard: https://youtu.be/GgrO_rBBsoE

## What Was Changed and Why

Profiling the unmodified starter repo on CPU (`record_20250620_190324.mp4` and `video_sample1.mp4`) showed five main issues:

1. **Per-frame ONNX session creation**: `Detector.detect()` recreated `ort.InferenceSession("models/yolov8n-face.onnx")` from disk on every detection call and ignored `num_threads`. Reusing one session built in `models.load_models()` eliminates the reload overhead.
2. **Thread-pool contention on hybrid CPUs**: `ORT_PARALLEL` with `intra=12, inter=12` caused heavy synchronization overhead on a 12-thread Intel i5-13420H (microbenchmark: YOLO `180.3 ms -> 36.0 ms`, ArcFace `59.5 ms -> 6.5 ms` after switching to `ORT_SEQUENTIAL` with `min(4, cpu_count)` threads).
3. **Unbounded `Gallery` growth**: `Gallery.add()` rebound a local variable (`lst = lst[:1] + lst[2:]`) instead of updating `self.embs[face_id]`, causing per-frame matrix rebuilds and a `-15%` throughput drop across a 60s video.
4. **Redundant detection, mirroring, and embedding calls**:
   - Empty frames always copied and flipped the full-res frame to run a second YOLO pass.
   - `Prefetcher` queued 48 raw 4MP/4K frames (~1.7 GB peak RSS on 4K) and added multi-second queue latency.
   - `Store.save_frame()` encoded full-res lossless PNGs to `logs/frames/` on every event.
   - `Pipeline` ran ArcFace inference on every active track every detection cycle.
5. **Crash-consistency race**: `Store.add_event()` committed the SQLite row before `Store.flush()` wrote the JPEG crop, causing `eval.py --kill-after` to fail with a missing crop.

## Architecture Overview

```
VideoSource / LiveSource (RTSP)
  -> Prefetcher (depth=4)
  -> AdaptiveScheduler (vcount/scheduler.py)
       strided green-channel motion check (~0.04 ms)
       skips calm/stable frames within [min_detection_skip, max_detection_skip]
       wakes early on scene motion; gates mirrored YOLO fallback
  -> Detector (vcount/detector.py)
       persistent ORT_SEQUENTIAL session, logit pre-filter, reused letterbox canvas
  -> Tracker (vcount/tracker.py)
       IoU matching with constant-velocity EMA box prediction
  -> Smart Embedding Reuse (vcount/pipeline.py, vcount/align.py)
       pre_quality() short-circuit before warpAffine; reuses confident non-crowded IDs
  -> Visits -> Crash-Safe Store (vcount/store.py)
       atomic tmp+fsync+rename JPEG crop before DB commit; DB->JSONL/log recovery
  -> PipelineProfiler (vcount/profiler.py) -> metrics.json
```

## Setup

Tested on Python 3.13.7 (also compatible with Python 3.11 / 3.12).

```bash
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_models.py # verifies/downloads weights into models/
```

Original model weights included in `models/`:
- `models/yolov8n-face.onnx` (12.3 MB)
- `models/w600k_mbf.onnx` (13.6 MB)

## Running

Video file or RTSP stream:

```bash
python run.py --source data/record_20250620_190324.mp4 --config config.json --out out/
python run.py --source rtsp://user:pass@camera-ip:554/stream --config config.json --out out_rtsp/
```

Scorecard and baseline comparison:

```bash
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out/ --baseline baseline_190324.json
python eval.py --source data/record_20250620_190324.mp4 --config config.json --out out_kill/ --kill-after 10
```

Unit/integration tests and optional live web monitor:

```bash
pytest -v
python dashboard.py --out out/ --port 8765
```

## Configuration (`config.json`)

The original starter config is kept in `config.baseline.json`.

| Key | Value | Notes |
| --- | --- | --- |
| `num_threads` | `0` | Auto-caps to `min(4, cpu_count)` under `ORT_SEQUENTIAL` |
| `detection_frame_skip` | `2` | Used as fallback when `adaptive_scheduler` is `false` |
| `det_input_size` | `640` | Kept at 640 (`512` missed a 55 px visitor on 4K `video_sample1.mp4`) |
| `det_conf` / `min_face_px` | `0.5` / `32` | Unchanged |
| `track_max_age_s` / `exit_grace_s` | `1.0` / `2.0` | Unchanged |
| `registration_min_quality` / `match_threshold` | `0.5` / `0.4` | Unchanged |
| `adaptive_scheduler` | `true` | Set `false` to revert strictly to fixed `detection_frame_skip` |
| `min_detection_skip` / `stable_detection_skip` / `max_detection_skip` | `2` / `4` / `6` | Hard ceiling of 6 frames (0.24 s at 25 fps) |
| `motion_wake_thresh` / `high_motion_thresh` | `0.018` / `0.035` | Strided pixel-change ratios |
| `mirror_mode` / `mirror_motion_thresh` | `"adaptive"` / `0.03` | Runs mirrored pass on active/lost tracks or strong motion |
| `small_face_px` | `72` | Keeps `min_detection_skip` when small faces are active |
| `embedding_reuse` / `embed_refresh_s` / `embed_confirm_hits` | `true` / `1.0` / `2` | Skips redundant ArcFace calls on confirmed non-crowded tracks |
| `prefetch_frames` / `save_debug_frames` | `4` / `false` | Bounds decode RAM/queue wait; disables full-res PNG dumps |

## Benchmark Hardware & Summary

Measured CPU-only on Windows 11 (`13th Gen Intel(R) Core(TM) i5-13420H`, 12 logical cores, 15.65 GB RAM; NVIDIA RTX 2050 4 GB unused).

| Video | Baseline | AstraCount | Speedup | p50 Latency | Peak RAM | Check |
| --- | --- | --- | --- | --- | --- | --- |
| `record_20250620_190324.mp4` (2688x1520, 60s) | 7.61 fps | **49.38 fps** (1.97x RT) | **6.49x** | 7108.9 -> **90.7 ms** | 908 -> **382 MB** | PASS (6 events, 3 visitors) |
| `video_sample1.mp4` (3840x2160, 8s) | 8.54 fps | **30.14 fps** (1.01x RT) | **3.53x** | 5322.7 -> **161.4 ms** | 1713 -> **673 MB** | PASS (12 events, 6 visitors) |

See [RESULTS.md](RESULTS.md) for the ablation study, per-stage timings, multi-video runs, and known limitations. Sample outputs are in `sample_output/`.

## Known Limitations

- On continuously crowded 4K scenes (`video_sample1.mp4`), the safety guard keeps detection at `min_detection_skip=2`, so `yolov8n-face.onnx` still accounts for ~82% of runtime.
- `w600k_mbf.onnx` exports batch=1 on its output tensor, so multiple faces in a single frame run sequentially.
- Development videos have no ground-truth ID annotations, so validation checks output completeness, crash consistency, and behavioral consistency against the baseline rather than labelled precision/recall.

This project is a part of a hackathon run by https://katomaran.com
