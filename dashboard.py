"""Lightweight zero-dependency monitoring dashboard for AstraCount output directories.

    python dashboard.py --out out/ --port 8765
"""
import argparse
import html
import json
import sqlite3
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import psutil

HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AstraCount - Visitor Intelligence Monitor</title>
<style>
  :root {
    --bg: #0b1220;
    --panel: #131d31;
    --panel2: #19253d;
    --border: #263552;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --green: #34d399;
    --red: #f87171;
    --amber: #fbbf24;
  }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, Segoe UI, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 20px 24px; }
  .topbar { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 21px; color: var(--accent); letter-spacing: -0.01em; }
  .sub { color: var(--muted); font-size: 13px; margin-top: 4px; }
  .controls { display: flex; align-items: center; gap: 10px; }
  select, button { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font-size: 13px; cursor: pointer; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; border: 1px solid var(--border); background: var(--panel); }
  .pill.live { color: var(--green); border-color: rgba(52,211,153,.4); }
  .pill.done { color: var(--accent); border-color: rgba(56,189,248,.4); }
  .pill.idle { color: var(--amber); border-color: rgba(251,191,36,.4); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: currentColor; }
  .banner { background: linear-gradient(90deg, rgba(56,189,248,.12), rgba(52,211,153,.10)); border: 1px solid rgba(56,189,248,.35); border-radius: 10px; padding: 10px 14px; margin-bottom: 16px; font-size: 13px; display: none; justify-content: space-between; flex-wrap: wrap; gap: 8px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(155px, 1fr)); gap: 12px; margin-bottom: 16px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
  .label { color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: .06em; font-weight: 600; }
  .val { font-size: 24px; font-weight: 700; margin-top: 4px; color: #f8fafc; }
  .hint { color: var(--muted); font-size: 12px; margin-top: 3px; }
  .two { display: grid; grid-template-columns: 1fr 1.15fr; gap: 16px; margin-bottom: 16px; }
  @media (max-width: 960px) { .two { grid-template-columns: 1fr; } }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 8px 6px; border-bottom: 1px solid var(--border); vertical-align: middle; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; text-transform: uppercase; }
  img.crop { width: 42px; height: 42px; object-fit: cover; border-radius: 6px; border: 1px solid #475569; background: #0f172a; }
  .tag-entry { color: var(--green); font-weight: 600; }
  .tag-exit { color: var(--red); font-weight: 600; }
  .bar-row { margin-bottom: 9px; font-size: 12.5px; }
  .bar-head { display: flex; justify-content: space-between; margin-bottom: 3px; }
  .bar-wrap { background: var(--bg); border-radius: 6px; height: 8px; overflow: hidden; }
  .bar { background: linear-gradient(90deg, #38bdf8, #818cf8); height: 100%; transition: width .25s ease; }
  .visitors-strip { display: grid; grid-template-columns: repeat(auto-fill, minmax(185px, 1fr)); gap: 10px; margin-top: 10px; }
  .vcard { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 10px; display: flex; gap: 10px; align-items: center; }
  .vmeta { font-size: 12px; line-height: 1.45; }
  .badge-active { color: var(--green); font-weight: 700; }
  .badge-left { color: var(--muted); }
  .regimes { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
  .rchip { background: var(--panel2); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 12px; }
  pre.logbox { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 11.5px; color: #cbd5e1; max-height: 190px; overflow-y: auto; margin: 10px 0 0; white-space: pre-wrap; word-break: break-word; }
  .spark { width: 100%; height: 95px; margin-top: 8px; display: block; }
</style>
</head>
<body>
  <div class="topbar">
    <div>
      <h1>AstraCount - Adaptive Visitor Intelligence Monitor</h1>
      <div class="sub" id="status">Connecting...</div>
    </div>
    <div class="controls">
      <span class="pill idle" id="runPill"><span class="dot"></span><span id="runState">IDLE</span></span>
      <label class="label" for="dirSel">Output:</label>
      <select id="dirSel"></select>
      <button onclick="refresh()">Refresh</button>
    </div>
  </div>

  <div class="banner" id="scoreBanner"></div>
  <div class="grid" id="kpis"></div>

  <div class="card" style="margin-bottom:16px;">
    <div class="label">Visitor Gallery &amp; Dwell Summary</div>
    <div class="visitors-strip" id="visitors"></div>
  </div>

  <div class="two">
    <div style="display:flex;flex-direction:column;gap:16px;">
      <div class="card">
        <div class="label">Pipeline Stage Breakdown</div>
        <div id="stages" style="margin-top:10px;"></div>
      </div>
      <div class="card">
        <div class="label">Adaptive Scheduler Regimes &amp; Throughput Profile</div>
        <div class="regimes" id="regimes"></div>
        <svg class="spark" id="fpsChart" viewBox="0 0 360 95" preserveAspectRatio="none"></svg>
      </div>
    </div>
    <div style="display:flex;flex-direction:column;gap:16px;">
      <div class="card">
        <div class="label">Recent Entry / Exit Events</div>
        <table>
          <thead><tr><th>Crop</th><th>Face</th><th>Event</th><th>Video Time</th><th>BBox</th></tr></thead>
          <tbody id="events"></tbody>
        </table>
      </div>
      <div class="card">
        <div class="label">Recent events.log Tail</div>
        <pre class="logbox" id="logtail">Waiting for events.log...</pre>
      </div>
    </div>
  </div>

<script>
const params = new URLSearchParams(window.location.search);
let activeDir = params.get('dir') || '';

function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

async function refresh() {
  try {
    const q = activeDir ? `?dir=${encodeURIComponent(activeDir)}` : '';
    const r = await fetch('/api/stats' + q);
    const d = await r.json();

    const sel = document.getElementById('dirSel');
    if (d.available_dirs && d.available_dirs.length) {
      const cur = sel.value || d.dir_name;
      sel.innerHTML = d.available_dirs.map(name =>
        `<option value="${esc(name)}" ${name === d.dir_name ? 'selected' : ''}>${esc(name)}</option>`
      ).join('');
      if (!activeDir) activeDir = d.dir_name;
    }

    const pill = document.getElementById('runPill');
    const rstate = document.getElementById('runState');
    pill.className = 'pill ' + (d.mode === 'live' ? 'live' : d.mode === 'completed' ? 'done' : 'idle');
    rstate.textContent = d.mode === 'live'
      ? `LIVE (${d.live_regime || 'running'})`
      : d.mode === 'completed' ? 'COMPLETED' : 'IDLE / EMPTY';

    document.getElementById('status').textContent =
      `Directory: ${d.out_dir} | Frames: ${d.frames_processed ?? 0} | System CPU: ${d.sys_cpu_pct}% | System RAM: ${d.sys_ram_used_gb}/${d.sys_ram_total_gb} GB`;

    const banner = document.getElementById('scoreBanner');
    if (d.scorecard) {
      const sc = d.scorecard;
      const base = sc.baseline ? ` | vs baseline: <b>${sc.baseline.speedup}x faster</b> (${sc.baseline.events_now} events)` : '';
      const pass = sc.output_check ? (sc.output_check.passed ? 'PASS' : 'FAIL') : 'n/a';
      banner.style.display = 'flex';
      banner.innerHTML = `<span><b>Scorecard (${esc(sc.source || '')})</b>: ${sc.speed?.fps ?? 'n/a'} fps (${sc.speed?.x_real_time ?? 'n/a'}x real-time), peak ${sc.memory_mb?.peak ?? 'n/a'} MB${base}</span><span>Output check: <b>${pass}</b></span>`;
    } else {
      banner.style.display = 'none';
    }

    const kpis = [
      ['Unique Visitors', d.unique_visitors, `${d.active_visitors} currently in view`],
      ['Entries / Exits', `${d.entries} / ${d.exits}`, d.entries === d.exits ? 'All visits closed' : 'Open visits active'],
      ['Throughput', d.fps !== null ? `${d.fps} fps` : 'n/a', d.wall_s !== null ? `Elapsed ${d.wall_s}s` : 'Waiting for run'],
      ['Latency p50', d.p50_ms !== null ? `${d.p50_ms} ms` : 'n/a', d.p95_ms !== null ? `p95: ${d.p95_ms} ms` : 'Per-frame read-to-done'],
      ['Det Skipped', d.det_skip_pct !== null ? `${d.det_skip_pct}%` : 'n/a', d.det_cycles !== null ? `${d.det_cycles} YOLO cycles` : 'Adaptive scheduler'],
      ['Embed Reused', d.embed_reuse_pct !== null ? `${d.embed_reuse_pct}%` : 'n/a', d.embed_runs !== null ? `${d.embed_runs} ArcFace runs` : 'Smart reuse'],
    ];
    document.getElementById('kpis').innerHTML = kpis.map(([k, v, h]) =>
      `<div class="card"><div class="label">${k}</div><div class="val">${esc(v)}</div><div class="hint">${esc(h)}</div></div>`
    ).join('');

    const dirParam = `&dir=${encodeURIComponent(d.dir_name)}`;
    document.getElementById('visitors').innerHTML = (d.visitors || []).map(v => {
      const status = v.active ? `<span class="badge-active">Active</span>` : `<span class="badge-left">Left (${v.dwell_s.toFixed(1)}s)</span>`;
      return `<div class="vcard"><img class="crop" src="/crop?path=${encodeURIComponent(v.crop)}${dirParam}" alt="">` +
        `<div class="vmeta"><div><b>Visitor #${v.face_id}</b> · ${status}</div>` +
        `<div style="color:var(--muted)">In: ${v.first_entry_s.toFixed(2)}s${v.last_exit_s !== null ? ` · Out: ${v.last_exit_s.toFixed(2)}s` : ''}</div></div></div>`;
    }).join('') || '<div style="color:var(--muted);font-size:13px;">No visitors recorded in this directory yet.</div>';

    const st = d.stages || {};
    const stMs = d.stage_ms || {};
    document.getElementById('stages').innerHTML = Object.entries(st).map(([name, pct]) =>
      `<div class="bar-row"><div class="bar-head"><span>${esc(name)}</span><span><b>${pct}%</b> (${stMs[name] ?? 0} ms)</span></div>` +
      `<div class="bar-wrap"><div class="bar" style="width:${Math.min(100, pct)}%"></div></div></div>`
    ).join('') || '<div style="color:var(--muted);font-size:13px;">Stage timings appear during or after a run.</div>';

    const reg = d.regimes || {};
    document.getElementById('regimes').innerHTML = Object.entries(reg).map(([k, v]) =>
      `<span class="rchip">${esc(k)}: <b>${v}</b></span>`
    ).join('') || '<span style="color:var(--muted);font-size:12px;">No scheduler data yet.</span>';

    const tenths = d.fps_by_tenth || [];
    const svg = document.getElementById('fpsChart');
    if (tenths.length) {
      const mx = Math.max(...tenths, 1);
      const bw = 360 / tenths.length;
      svg.innerHTML = tenths.map((f, i) => {
        const h = Math.max(4, (f / mx) * 68);
        const x = i * bw + 3;
        const y = 78 - h;
        return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(4, bw - 6).toFixed(1)}" height="${h.toFixed(1)}" rx="3" fill="#38bdf8" opacity="0.85"></rect>` +
               `<text x="${(x + (bw - 6)/2).toFixed(1)}" y="91" fill="#94a3b8" font-size="9" text-anchor="middle">${Math.round(f)}</text>`;
      }).join('');
    } else {
      svg.innerHTML = `<text x="180" y="50" fill="#64748b" font-size="12" text-anchor="middle">Throughput-by-tenth chart renders once run completes</text>`;
    }

    document.getElementById('events').innerHTML = (d.recent_events || []).map(e =>
      `<tr><td><img class="crop" src="/crop?path=${encodeURIComponent(e.crop)}${dirParam}" alt=""></td>` +
      `<td>#${e.face_id}</td><td class="tag-${e.event}">${esc(e.event)}</td>` +
      `<td>${Number(e.video_time_s).toFixed(2)}s</td><td>[${e.bbox.join(', ')}]</td></tr>`
    ).join('') || '<tr><td colspan="5" style="color:var(--muted)">No events yet.</td></tr>';

    document.getElementById('logtail').textContent = d.log_tail || 'No events.log lines yet.';
  } catch (err) {
    document.getElementById('status').textContent = 'Dashboard polling error (retrying...): ' + err;
  }
}

document.getElementById('dirSel').addEventListener('change', e => {
  activeDir = e.target.value;
  const u = new URL(window.location);
  u.searchParams.set('dir', activeDir);
  history.replaceState(null, '', u);
  refresh();
});

refresh();
setInterval(refresh, 1500);
</script>
</body>
</html>
"""


def _read_json(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, json.JSONDecodeError):
        return None


def _discover_dirs(base_root: Path, primary: Path):
    candidates = []
    seen = set()
    for p in [primary] + sorted(base_root.glob("out*")) + [base_root / "sample_output"]:
        try:
            rp = p.resolve()
        except OSError:
            continue
        if rp in seen:
            continue
        if rp == primary.resolve() or (
            rp.is_dir() and any((rp / f).exists() for f in ("events.jsonl", "visitors.db", "metrics.json", "live_status.json"))
        ):
            seen.add(rp)
            candidates.append(p.name)
    return candidates


def collect_stats(out_dir: Path, base_root: Path = None):
    events = []
    jsonl = out_dir / "events.jsonl"
    if jsonl.exists():
        for line in jsonl.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    unique_visitors = 0
    db_path = out_dir / "visitors.db"
    if db_path.exists():
        try:
            con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
            unique_visitors = con.execute("SELECT COUNT(*) FROM faces").fetchone()[0]
            con.close()
        except sqlite3.Error:
            unique_visitors = len({e.get("face_id") for e in events if "face_id" in e})

    open_faces = set()
    entries = exits = 0
    per_face = {}
    for e in events:
        fid = e.get("face_id")
        ev_type = e.get("event")
        t_s = float(e.get("video_time_s", 0.0))
        if ev_type == "entry":
            entries += 1
            open_faces.add(fid)
            rec = per_face.setdefault(fid, {"face_id": fid, "first_entry_s": t_s, "last_exit_s": None, "crop": e.get("crop", ""), "active": True})
            rec["active"] = True
        elif ev_type == "exit":
            exits += 1
            open_faces.discard(fid)
            rec = per_face.setdefault(fid, {"face_id": fid, "first_entry_s": t_s, "last_exit_s": t_s, "crop": e.get("crop", ""), "active": False})
            rec["last_exit_s"] = t_s
            rec["active"] = False

    visitors = []
    for fid in sorted(per_face):
        v = per_face[fid]
        dwell = max(0.0, (v["last_exit_s"] - v["first_entry_s"])) if v["last_exit_s"] is not None else 0.0
        visitors.append({**v, "dwell_s": round(dwell, 2)})

    metrics = _read_json(out_dir / "metrics.json")
    live = _read_json(out_dir / "live_status.json")
    scorecard = _read_json(out_dir / "scorecard.json")

    if live and live.get("running"):
        mode = "live"
        tel = live
    elif metrics:
        mode = "completed"
        tel = metrics
    else:
        mode = "idle"
        tel = {}

    ac = tel.get("astracount", {})
    log_path = out_dir / "events.log"
    log_tail = ""
    if log_path.exists():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-15:])

    vm = psutil.virtual_memory()
    return {
        "dir_name": out_dir.name,
        "available_dirs": _discover_dirs(base_root, out_dir) if base_root else [out_dir.name],
        "out_dir": str(out_dir),
        "mode": mode,
        "live_regime": tel.get("regime"),
        "frames_processed": tel.get("frames_processed"),
        "wall_s": tel.get("wall_s"),
        "unique_visitors": unique_visitors,
        "active_visitors": len(open_faces),
        "entries": entries,
        "exits": exits,
        "fps": tel.get("fps"),
        "p50_ms": tel.get("latency_ms_p50"),
        "p95_ms": tel.get("latency_ms_p95"),
        "det_cycles": ac.get("det_cycles"),
        "det_skip_pct": ac.get("det_skip_pct"),
        "embed_runs": ac.get("embed_runs"),
        "embed_reuse_pct": ac.get("embed_reuse_pct"),
        "stages": ac.get("stage_pct_of_wall"),
        "stage_ms": ac.get("stage_ms_total"),
        "regimes": ac.get("regimes"),
        "fps_by_tenth": tel.get("fps_by_tenth"),
        "scorecard": scorecard,
        "visitors": visitors,
        "sys_cpu_pct": psutil.cpu_percent(interval=None),
        "sys_ram_used_gb": round(vm.used / 2**30, 2),
        "sys_ram_total_gb": round(vm.total / 2**30, 2),
        "recent_events": list(reversed(events[-15:])),
        "log_tail": log_tail,
    }


def make_handler(out_dir: Path):
    default_out = out_dir.resolve()
    base_root = default_out.parent

    def _resolve_dir(name):
        if not name:
            return default_out
        candidate = (base_root / name).resolve()
        if candidate.parent != base_root and candidate != default_out:
            return default_out
        if candidate.is_dir():
            return candidate
        return default_out

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/stats":
                target_dir = _resolve_dir(qs.get("dir", [""])[0])
                body = json.dumps(collect_stats(target_dir, base_root=base_root)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/crop":
                target_dir = _resolve_dir(qs.get("dir", [""])[0])
                rel = qs.get("path", [""])[0]
                target = (target_dir / rel).resolve()
                if target_dir not in target.parents or not target.is_file():
                    self.send_error(404, html.escape("crop not found"))
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Access-Control-Allow-Origin", "*")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return

    return Handler


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="out", help="AstraCount output directory to monitor")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    server = ReusableThreadingHTTPServer((args.host, args.port), make_handler(out_dir))
    print(f"AstraCount dashboard serving {out_dir} at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
