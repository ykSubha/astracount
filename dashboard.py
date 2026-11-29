"""Lightweight zero-dependency monitoring dashboard for an AstraCount output directory.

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
<title>AstraCount — Visitor Intelligence Monitor</title>
<style>
  body { font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }
  h1 { margin:0 0 4px; font-size:22px; color:#38bdf8; }
  .sub { color:#94a3b8; font-size:13px; margin-bottom:20px; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(170px, 1fr)); gap:12px; margin-bottom:20px; }
  .card { background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px; }
  .label { color:#94a3b8; font-size:12px; text-transform:uppercase; letter-spacing:.05em; }
  .val { font-size:26px; font-weight:700; margin-top:4px; color:#f8fafc; }
  .two { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
  @media (max-width: 900px) { .two { grid-template-columns:1fr; } }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px; border-bottom:1px solid #334155; }
  th { color:#94a3b8; font-weight:600; }
  img.crop { width:44px; height:44px; object-fit:cover; border-radius:6px; border:1px solid #475569; }
  .tag-entry { color:#34d399; font-weight:600; }
  .tag-exit { color:#f87171; font-weight:600; }
  .bar-wrap { background:#0f172a; border-radius:6px; height:10px; overflow:hidden; margin-top:4px; }
  .bar { background:#38bdf8; height:100%; }
</style>
</head>
<body>
  <h1>AstraCount — Adaptive Visitor Intelligence Monitor</h1>
  <div class="sub" id="status">Refreshing every 2s...</div>
  <div class="grid" id="kpis"></div>
  <div class="two">
    <div class="card">
      <div class="label">Pipeline Stage Breakdown &amp; Adaptive Telemetry</div>
      <div id="stages" style="margin-top:10px;font-size:13px;"></div>
    </div>
    <div class="card">
      <div class="label">Recent Visitor Events</div>
      <table>
        <thead><tr><th>Crop</th><th>Face ID</th><th>Event</th><th>Video Time</th><th>BBox</th></tr></thead>
        <tbody id="events"></tbody>
      </table>
    </div>
  </div>
<script>
async function refresh() {
  const r = await fetch('/api/stats');
  const d = await r.json();
  document.getElementById('status').textContent =
    `Output: ${d.out_dir} | System CPU: ${d.sys_cpu_pct}% | System RAM: ${d.sys_ram_used_gb}/${d.sys_ram_total_gb} GB`;
  const kpis = [
    ['Unique Visitors', d.unique_visitors],
    ['Active Now', d.active_visitors],
    ['Entries / Exits', `${d.entries} / ${d.exits}`],
    ['Throughput', d.fps !== null ? `${d.fps} fps` : 'running...'],
    ['Latency p50', d.p50_ms !== null ? `${d.p50_ms} ms` : 'n/a'],
    ['Det Skipped', d.det_skip_pct !== null ? `${d.det_skip_pct}%` : 'n/a'],
    ['Embed Reused', d.embed_reuse_pct !== null ? `${d.embed_reuse_pct}%` : 'n/a'],
  ];
  document.getElementById('kpis').innerHTML = kpis.map(([k, v]) =>
    `<div class="card"><div class="label">${k}</div><div class="val">${v}</div></div>`
  ).join('');
  const st = d.stages || {};
  document.getElementById('stages').innerHTML = Object.entries(st).map(([name, pct]) =>
    `<div style="margin-bottom:8px;"><div>${name}: <b>${pct}%</b></div>` +
    `<div class="bar-wrap"><div class="bar" style="width:${Math.min(100, pct)}%"></div></div></div>`
  ).join('') || '<div style="color:#94a3b8">metrics.json appears once run completes.</div>';
  document.getElementById('events').innerHTML = d.recent_events.map(e =>
    `<tr><td><img class="crop" src="/crop?path=${encodeURIComponent(e.crop)}" alt=""></td>` +
    `<td>#${e.face_id}</td><td class="tag-${e.event}">${e.event}</td>` +
    `<td>${Number(e.video_time_s).toFixed(2)}s</td><td>[${e.bbox.join(', ')}]</td></tr>`
  ).join('');
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def collect_stats(out_dir: Path):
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
    for e in events:
        if e.get("event") == "entry":
            entries += 1
            open_faces.add(e.get("face_id"))
        elif e.get("event") == "exit":
            exits += 1
            open_faces.discard(e.get("face_id"))

    metrics = {}
    mpath = out_dir / "metrics.json"
    if mpath.exists():
        try:
            metrics = json.loads(mpath.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    ac = metrics.get("astracount", {})
    vm = psutil.virtual_memory()
    return {
        "out_dir": str(out_dir),
        "unique_visitors": unique_visitors,
        "active_visitors": len(open_faces),
        "entries": entries,
        "exits": exits,
        "fps": metrics.get("fps"),
        "p50_ms": metrics.get("latency_ms_p50"),
        "det_skip_pct": ac.get("det_skip_pct"),
        "embed_reuse_pct": ac.get("embed_reuse_pct"),
        "stages": ac.get("stage_pct_of_wall"),
        "sys_cpu_pct": psutil.cpu_percent(interval=None),
        "sys_ram_used_gb": round(vm.used / 2**30, 2),
        "sys_ram_total_gb": round(vm.total / 2**30, 2),
        "recent_events": list(reversed(events[-15:])),
    }


def make_handler(out_dir: Path):
    resolved_out = out_dir.resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/api/stats":
                body = json.dumps(collect_stats(resolved_out)).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif parsed.path == "/crop":
                qs = urllib.parse.parse_qs(parsed.query)
                rel = qs.get("path", [""])[0]
                target = (resolved_out / rel).resolve()
                if resolved_out not in target.parents or not target.is_file():
                    self.send_error(404, html.escape("crop not found"))
                    return
                data = target.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404)

        def log_message(self, format, *args):
            return

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="out", help="AstraCount output directory to monitor")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(out_dir))
    print(f"AstraCount dashboard serving {out_dir} at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
