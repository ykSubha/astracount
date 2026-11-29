# Benchmark & Ablation Results

All runs below were measured CPU-only on Windows 11 (`13th Gen Intel(R) Core(TM) i5-13420H`, 12 logical cores, 15.65 GB RAM) using `eval.py` and the original ONNX weights.

> Development tests use recordings from the provided `data/` folder; final evaluation runs on Katomaran's own test videos. Because the supplied videos do not include ground-truth identity labels, output checks reflect `eval.py` consistency/crash tests and comparison against the unmodified starter repo.

## 1. Baseline vs. Final Comparison

### `record_20250620_190324.mp4` (1,502 frames, 60.0 s, 2688x1520 @ 25.03 fps)

| Metric | Unmodified Starter | Final (`config.json`) | Change |
| --- | --- | --- | --- |
| Throughput | 7.61 fps (0.30x RT) | **49.38 fps** (1.97x RT) | **6.49x** |
| First -> Last tenth FPS | 8.09 -> 6.89 fps (-15%) | 36.70 -> **46.79 fps** (+27%) | No decay |
| Wall-clock time | 198.77 s | **30.42 s** | 6.53x shorter |
| Latency (p50 / p95 / max) | 7108.9 / 7815.5 / 10165.5 ms | **90.7 / 241.8 / 274.2 ms** | 78.4x lower p50 |
| CPU-seconds (avg cores) | 1379.1 s (6.94 cores) | **169.8 s** (5.46 cores) | 8.12x less CPU |
| Peak RSS | 908 MB | **382 MB** | 2.38x less RAM |
| Output check | PASS (6 events, 3 visitors) | **PASS** (6 events, 3 visitors) | Same counts |
| `--kill-after 10` | Not tested on 190324 | **PASS** (7 events, 3 visitors) | Crash-safe |

### `video_sample1.mp4` (240 frames, 8.0 s, 3840x2160 @ 29.97 fps, dense multi-visitor)

| Metric | Unmodified Starter | Final (`config.json`) | Change |
| --- | --- | --- | --- |
| Throughput | 8.54 fps (0.28x RT) | **30.14 fps** (1.01x RT) | **3.53x** |
| Latency (p50 / p95 / max) | 5322.7 / 6634.4 / 7121.3 ms | **161.4 / 197.8 / 233.4 ms** | 33.0x lower p50 |
| CPU-seconds (avg cores) | 223.7 s (7.68 cores) | **59.1 s** (6.78 cores) | 3.79x less CPU |
| Peak RSS | 1713 MB | **673 MB** | 2.55x less RAM |
| Output check | PASS (12 events, 6 visitors) | **PASS** (12 events, 6 visitors) | Same counts |
| `--kill-after` | **FAIL** (`2_entry_0.80.jpg` missing) | **PASS** (`1.5s` & `2.5s`) | Fixed crop race |

### Notes on Timestamp Differences vs. Baseline

`eval.py --baseline` reported `4/6` (`190324`) and `10/12` (`sample1`) event timestamps within `0.25 s` of the baseline:
- In `190324`, velocity-predicted IoU kept visitor 1 tracked from initial small-face appearance at `7.55 s` instead of losing the early frames and starting at `8.31 s`.
- In `sample1`, the baseline's pure-IoU tracker dropped walking visitor 3 at `3.47 s`, whereas velocity prediction held the track until `7.94 s` (end of clip).

## 2. Ablation Study (`det_input_size = 640`)

### `record_20250620_190324.mp4`

| Configuration | FPS | Speedup | p50 (ms) | CPU-s | Peak RAM | Det Skip % | Mirror Runs | Embed Reuse % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Unmodified starter | 7.61 | 1.00x | 7108.9 | 1379.1 | 908 MB | 50.0% | ~513 | 0.0% |
| 2. + Basic CPU fixes (persistent ORT sequential, gallery fix, prefetch=4, no PNG) | 21.25 | 2.79x | 275.5 | 329.1 | 384 MB | 50.0% | 513 | 0.0% |
| 3. + Adaptive scheduler only | 38.94 | 5.12x | 109.2 | 200.6 | 385 MB | 66.1% | 74 | 0.0% |
| 4. + Embedding reuse only | 22.80 | 3.00x | 263.4 | 308.5 | 385 MB | 50.0% | 513 | 87.2% |
| 5/6. Combined (pre-`MEMORY` journal) | 42.51 | 5.59x | 102.0 | 189.3 | 381 MB | 66.1% | 74 | 83.6% |
| 6b. Final (`config.json` + `MEMORY` journal) | **49.38** | **6.49x** | **90.7** | **169.8** | **382 MB** | **66.1%** | **74** | **83.6%** |

### `video_sample1.mp4`

| Configuration | FPS | Speedup | p50 (ms) | CPU-s | Peak RAM | Det Skip % | Embed Reuse % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1. Unmodified starter | 8.54 | 1.00x | 5322.7 | 223.7 | 1713 MB | 50.0% | 0.0% |
| 2. + Basic CPU fixes | 23.72 | 2.78x | 191.0 | 68.3 | 671 MB | 50.0% | 0.0% |
| 3. + Adaptive scheduler only | 24.57 | 2.88x | 192.7 | 67.6 | 676 MB | 50.0% | 0.0% |
| 4. + Embedding reuse only | 24.20 | 2.83x | 198.0 | 64.0 | 669 MB | 50.0% | 31.8% |
| 6b. Final (`config.json`) | **30.14** | **3.53x** | **161.4** | **59.1** | **673 MB** | **50.0%** | **31.8%** |

## 3. Stage Breakdown (from `metrics.json`)

| Stage | `190324` (30.42 s total) | `sample1` (7.96 s total) |
| --- | --- | --- |
| Primary YOLO (`detect`) | 25,455.0 ms (83.7%) | 6,496.1 ms (81.6%) |
| Mirrored YOLO (`mirror`) | 2,596.5 ms (8.5%) | 0.0 ms (0.0%) |
| Motion check (`motion`) | 391.6 ms (1.3%) | 59.8 ms (0.8%) |
| Align & quality (`align_quality`) | 15.5 ms (0.1%) | 238.1 ms (3.0%) |
| ArcFace (`embed`) | 65.5 ms (0.2%) | 83.4 ms (1.0%) |
| Store / DB / crops (`store`) | 71.6 ms (0.2%) | 69.4 ms (0.9%) |
| Tracker (`track`) | 25.0 ms (0.1%) | 26.6 ms (0.3%) |

## 4. Additional Video Validation

Checked across 5 other 60s `2688x1520` clips from `data/`:

| Recording | FPS | Real-Time | p50 | Peak RAM | Result |
| --- | --- | --- | --- | --- | --- |
| `record_20250620_183903.mp4` | 37.63 | 1.50x | 152.5 ms | 381 MB | PASS (12 events, 6 visitors) |
| `record_20250620_184807.mp4` | 33.89 | 1.35x | 163.6 ms | 383 MB | PASS (16 events, 8 visitors) |
| `record_20250620_185210.mp4` | 44.05 | 1.76x | 98.0 ms | 385 MB | PASS (6 events, 3 visitors) |
| `record_20250620_190626.mp4` | 62.80 | 2.51x | 45.6 ms | 376 MB | PASS (2 events, 1 visitor) |
| `record_20250620_184605.mp4` | 51.31 | 2.05x | 49.8 ms | 375 MB | 0 visitors (only distant ~32 px faces below `registration_min_quality=0.5`) |

## 5. `det_input_size` 512 vs 640 Check

Lowering `det_input_size` to `512` increased speed (`56.30 fps` on `190324`), but on 4K `video_sample1.mp4` a distant 55 px face shrunk to ~7.3 px and was missed while producing two 1-frame transient tracks. `det_input_size` was therefore kept at `640`.

## 6. Limitations

- Throughput on continuously crowded scenes remains bounded by `yolov8n-face.onnx` CPU inference (~82–84% of wall time).
- `AdaptiveScheduler` can defer a silent low-motion entry (`motion < 0.018`) by up to `max_detection_skip` frames (0.24 s at 25 fps).
- `Store` uses `PRAGMA journal_mode=MEMORY` so Windows `TerminateProcess` never leaves a hot `-journal` or `-wal` file blocking `?mode=ro` inspection; this handles process kills cleanly, though unexpected OS/power loss during a DB page write relies on OS flush rather than an on-disk rollback journal.
