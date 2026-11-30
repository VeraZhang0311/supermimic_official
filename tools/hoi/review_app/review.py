"""Review the clips a teacher failed on, by eye, and export a keep / drop table.

``prepare`` (cluster or local) joins a ``sim_rollouts.py`` output (clips.csv, eval.json,
physics.json) with ``render_eval.py render``'s videos of the failed clips into one
``clips.json``: every clip of the library with its verdicts and errors, and for a failed
clip its video and stills. ``serve`` (local, Python standard library only) shows the
failed clips in a browser page (``index.html`` next to this file): play each video, mark
it keep or drop, add a note. Decisions are saved to ``decisions.json`` in the data
directory after every change. ``/api/export.csv`` (the page's export button) writes one
row per clip of the library: clips that passed are kept, unscored clips dropped, failed
clips get the reviewer's decision (``undecided`` until one is made).

  python review.py prepare --rollout DIR --videos DIR --out DATA_DIR
  python review.py serve --data DATA_DIR [--port 8765]

DATA_DIR holds clips.json and videos/ (the render's mp4, jpg and render.json files).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import mimetypes
import os
import re
import sys
import threading
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

HERE = Path(__file__).resolve().parent
DECISIONS = ("keep", "drop")
METRICS = (
  "body_err_m/mean", "object_pos_err_m/mean", "object_ori_err_deg/mean", "left_hand_err_m/mean",
  "right_hand_err_m/mean", "joint_rmse_rad/mean", "action_saturation/mean",
)  # fmt: skip
EXPORT_FIELDS = (
  "name", "clip", "dataset", "split", "object", "variant", "contact", "trimmed", "ref_frames",
  "start_frame", "sim_frames", "seconds", "scored", "verdict", "body_and_object_pose_pass", "phc_pass",
  "object_pose_pass", "fell", "first_fail_s", *[m.replace("/", "_") for m in METRICS], "decision",
  "decided_by", "note", "reviewed_at", "rollout_file",
)  # fmt: skip


# ---------------------------------------------------------------- prepare


def _num(v):
  if v is None or v == "":
    return None
  try:
    f = float(v)
  except (TypeError, ValueError):
    return v
  return None if f != f or f in (float("inf"), float("-inf")) else f


def prepare(args) -> None:
  rollout, videos, out = Path(args.rollout), Path(args.videos), Path(args.out)
  ev = json.loads((rollout / "eval.json").read_text(encoding="utf-8"))
  verdicts = {c["clip"]: c for c in ev["clips"]}
  rows = list(csv.DictReader((rollout / "clips.csv").open(encoding="utf-8")))
  if len(rows) != len(verdicts):
    raise SystemExit(f"clips.csv has {len(rows)} clips, eval.json {len(verdicts)}")
  renders = {}
  for p in sorted(videos.glob("*.render.json")):
    r = json.loads(p.read_text(encoding="utf-8"))
    stills = sorted(q.name for q in videos.glob(f"{glob_escape(r['name'])}_*.jpg"))
    renders[r["clip"]] = {
      "video": r.get("video", f"{r['name']}.mp4"),
      "stills": stills,
      "video_frames": r["frames"],
      "fk_max_error_m": r["fk_max_error_m"],
      "order": r["order"],
    }
  clips, missing = [], []
  for i, row in enumerate(rows):
    cid = f"{row['dataset']}:{row['name']}"
    v = verdicts.get(cid)
    if v is None:
      raise SystemExit(f"{cid} of clips.csv is not in eval.json")
    scored = row["scored"] == "1"
    passed = row["body_and_object_pose_pass"] == "1"
    verdict = "unscored" if not scored else ("pass" if passed else "fail")
    c = {
      "index": i,
      "id": cid,
      "name": row["name"],
      "dataset": row["dataset"],
      "split": row["split"],
      "object": row["object"],
      "variant": row["variant"],
      "contact": row["contact"],
      "trimmed": row.get("trimmed") == "1",
      "ref_frames": int(row["ref_frames"]),
      "start_frame": int(row["start_frame"]),
      "sim_frames": int(row["sim_frames"]),
      "seconds": _num(v.get("seconds")),
      "scored": scored,
      "verdict": verdict,
      "body_and_object_pose_pass": passed,
      "phc_pass": row["phc_pass"] == "1",
      "object_pose_pass": row["object_pose_pass"] == "1",
      "fell": row["fell"] == "1",
      "first_fail_s": _num(row["first_fail_s"]),
      "fall_s": _num(v.get("fall_s")),
      "metrics": {m: _num(v.get(m)) for m in METRICS},
      "rollout_file": row["file"],
    }
    if cid in renders:
      c.update(renders[cid])
    elif verdict == "fail":
      missing.append(cid)
    clips.append(c)
  if missing and not args.allow_missing:
    raise SystemExit(f"{len(missing)} failed clips have no video, e.g. {missing[:3]}")
  physics = rollout / "physics.json"
  thresholds = json.loads(physics.read_text())["eval"] if physics.exists() else {}
  scal = ev.get("scalars", {})
  meta = {
    "title": args.title,
    "run_dir": ev.get("run_dir"),
    "wandb_run": ev.get("wandb_run"),
    "library": ev.get("eval_lib"),
    "physics": ev.get("physics"),
    "rollout": str(rollout),
    "thresholds": thresholds,
    "scalars": {k: scal[k] for k in scal if k.startswith("Eval/all/")},
    "prepared": datetime.now().isoformat(timespec="seconds"),
    "counts": {
      k: sum(c["verdict"] == k for c in clips) for k in ("pass", "fail", "unscored")
    },
    "missing_videos": missing,
  }
  out.mkdir(parents=True, exist_ok=True)
  (out / "clips.json").write_text(
    json.dumps({"meta": meta, "clips": clips}, ensure_ascii=False, indent=1), encoding="utf-8"
  )
  n = meta["counts"]
  print(
    f"{len(clips)} clips: {n['pass']} pass, {n['fail']} fail ({n['fail'] - len(missing)} with video), "
    f"{n['unscored']} unscored; wrote {out / 'clips.json'}"
  )


def glob_escape(s: str) -> str:
  return re.sub(r"([\[\]*?])", r"[\1]", s)


# ---------------------------------------------------------------- serve


class Store:
  """The library's clips and the reviewer's decisions, saved after every change."""

  def __init__(self, data: Path):
    self.data = data
    doc = json.loads((data / "clips.json").read_text(encoding="utf-8"))
    self.meta, self.clips = doc["meta"], doc["clips"]
    self.by_id = {c["id"]: c for c in self.clips}
    self.path = data / "decisions.json"
    self.lock = threading.Lock()
    self.decisions = (
      json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
    )
    unknown = [k for k in self.decisions if k not in self.by_id]
    if unknown:
      raise SystemExit(f"decisions.json names clips that are not in clips.json: {unknown[:3]}")

  def set(self, cid: str, fields: dict) -> dict:
    """Update a failed clip's ``decision`` (keep / drop / None to clear) and / or ``note``;
    a field left out keeps its value."""
    c = self.by_id.get(cid)
    if c is None:
      raise KeyError(cid)
    if c["verdict"] != "fail":
      raise ValueError("only failed clips are reviewed")
    decision = fields.get("decision")
    if decision is not None and decision not in DECISIONS:
      raise ValueError(f"decision must be one of {DECISIONS} or null")
    note = fields.get("note")
    if note is not None and not isinstance(note, str):
      raise ValueError("note must be a string")
    with self.lock:
      entry = dict(self.decisions.get(cid, {}))
      if "decision" in fields:
        entry["decision"] = decision
      if note is not None:
        entry["note"] = note.strip()
      entry["updated"] = datetime.now().isoformat(timespec="seconds")
      if entry.get("decision") is None and not entry.get("note"):
        self.decisions.pop(cid, None)
      else:
        self.decisions[cid] = entry
      tmp = self.path.with_suffix(".json.tmp")
      tmp.write_text(json.dumps(self.decisions, ensure_ascii=False, indent=1), encoding="utf-8")
      os.replace(tmp, self.path)
      return self.decisions.get(cid, {"decision": None})

  def export_rows(self) -> list[dict]:
    rows = []
    with self.lock:
      decisions = dict(self.decisions)
    for c in self.clips:
      d = decisions.get(c["id"], {})
      if c["verdict"] == "pass":
        decision, by = "keep", "auto_pass"
      elif c["verdict"] == "unscored":
        decision, by = "drop", "auto_unscored"
      else:
        decision = d.get("decision") or "undecided"
        by = "review" if d.get("decision") else ""
      rows.append(
        {
          "name": c["name"],
          "clip": c["id"],
          "dataset": c["dataset"],
          "split": c["split"],
          "object": c["object"],
          "variant": c["variant"],
          "contact": c["contact"],
          "trimmed": int(c["trimmed"]),
          "ref_frames": c["ref_frames"],
          "start_frame": c["start_frame"],
          "sim_frames": c["sim_frames"],
          "seconds": c["seconds"],
          "scored": int(c["scored"]),
          "verdict": c["verdict"],
          "body_and_object_pose_pass": int(c["body_and_object_pose_pass"]),
          "phc_pass": int(c["phc_pass"]),
          "object_pose_pass": int(c["object_pose_pass"]),
          "fell": int(c["fell"]),
          "first_fail_s": "" if c["first_fail_s"] is None else c["first_fail_s"],
          **{
            m.replace("/", "_"): "" if c["metrics"].get(m) is None else round(c["metrics"][m], 5)
            for m in METRICS
          },
          "decision": decision,
          "decided_by": by,
          "note": d.get("note", ""),
          "reviewed_at": d.get("updated", "") if by == "review" else "",
          "rollout_file": c["rollout_file"],
        }
      )
    return rows

  def export_csv(self) -> tuple[bytes, Path]:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=EXPORT_FIELDS, lineterminator="\n")
    w.writeheader()
    w.writerows(self.export_rows())
    body = buf.getvalue().encode("utf-8-sig")  # BOM: Excel reads the notes as UTF-8
    path = self.data / f"review_{datetime.now():%Y%m%d_%H%M%S}.csv"
    path.write_bytes(body)
    return body, path


class Handler(BaseHTTPRequestHandler):
  store: Store
  server_version = "hoi-review/1"

  def log_message(self, fmt, *args):  # quiet: only errors
    if args and str(args[1])[:1] in "45":
      sys.stderr.write(f"{self.address_string()} {fmt % args}\n")

  def _send(self, code: int, body: bytes, ctype: str, headers: dict | None = None) -> None:
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Content-Length", str(len(body)))
    self.send_header("Cache-Control", "no-store")
    for k, v in (headers or {}).items():
      self.send_header(k, v)
    self.end_headers()
    if self.command != "HEAD":
      self.wfile.write(body)

  def _json(self, obj, code: int = 200) -> None:
    self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

  def do_HEAD(self):
    self.do_GET()

  def do_GET(self):
    path = unquote(urlparse(self.path).path)
    if path in ("/", "/index.html"):
      self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
    elif path == "/api/state":
      s = self.store
      with s.lock:
        decisions = dict(s.decisions)
      self._json({"meta": s.meta, "clips": s.clips, "decisions": decisions})
    elif path == "/api/export.csv":
      body, saved = self.store.export_csv()
      self._send(200, body, "text/csv; charset=utf-8", {
        "Content-Disposition": f'attachment; filename="{saved.name}"', "X-Saved-To": saved.name,
      })  # fmt: skip
    elif path.startswith("/videos/"):
      self._file(self.store.data / "videos", path[len("/videos/") :])
    else:
      self._send(404, b"not found", "text/plain")

  def do_POST(self):
    if urlparse(self.path).path != "/api/decision":
      return self._send(404, b"not found", "text/plain")
    try:
      req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
      entry = self.store.set(req["clip"], {k: req[k] for k in ("decision", "note") if k in req})
    except KeyError as e:
      return self._json({"error": f"unknown clip {e}"}, 400)
    except (ValueError, json.JSONDecodeError) as e:
      return self._json({"error": str(e)}, 400)
    self._json({"clip": req["clip"], **entry})

  def _file(self, root: Path, rel: str) -> None:
    """A file under ``root``, with HTTP range requests (the browser seeks in videos)."""
    f = (root / rel).resolve()
    if root.resolve() not in f.parents or not f.is_file():
      return self._send(404, b"not found", "text/plain")
    size = f.stat().st_size
    ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
    start, end, code = 0, size - 1, 200
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
    if m and (m[1] or m[2]):
      if m[1]:
        start, end = int(m[1]), min(int(m[2]) if m[2] else size - 1, size - 1)
      else:  # the last N bytes
        start = max(0, size - int(m[2]))
      if start > end:
        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
        self.send_header("Content-Range", f"bytes */{size}")
        self.end_headers()
        return
      code = 206
    self.send_response(code)
    self.send_header("Content-Type", ctype)
    self.send_header("Accept-Ranges", "bytes")
    self.send_header("Content-Length", str(end - start + 1))
    self.send_header("Cache-Control", "max-age=3600")
    if code == 206:
      self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    self.end_headers()
    if self.command == "HEAD":
      return
    try:
      with f.open("rb") as fh:
        fh.seek(start)
        left = end - start + 1
        while left > 0:
          chunk = fh.read(min(1 << 20, left))
          if not chunk:
            break
          self.wfile.write(chunk)
          left -= len(chunk)
    except (ConnectionResetError, BrokenPipeError, ConnectionAbortedError):
      pass  # the browser dropped a range it no longer needs


def serve(args) -> None:
  data = Path(args.data)
  Handler.store = Store(data)
  httpd = ThreadingHTTPServer((args.host, args.port), Handler)
  httpd.daemon_threads = True
  n = Handler.store.meta["counts"]
  print(
    f"reviewing {n['fail']} failed clips of {len(Handler.store.clips)} "
    f"({len(Handler.store.decisions)} decided so far); open http://{args.host}:{args.port}/",
    flush=True,
  )
  try:
    httpd.serve_forever()
  except KeyboardInterrupt:
    pass


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = ap.add_subparsers(dest="cmd", required=True)
  p = sub.add_parser("prepare")
  p.add_argument("--rollout", required=True, help="sim_rollouts.py output (clips.csv, eval.json)")
  p.add_argument("--videos", required=True, help="render_eval.py render output of the failed clips")
  p.add_argument("--out", required=True)
  p.add_argument("--title", default="HOI failure review")
  p.add_argument("--allow-missing", action="store_true", help="accept failed clips without a video")
  s = sub.add_parser("serve")
  s.add_argument("--data", required=True)
  s.add_argument("--host", default="127.0.0.1")
  s.add_argument("--port", type=int, default=8765)
  args = ap.parse_args()
  {"prepare": prepare, "serve": serve}[args.cmd](args)


if __name__ == "__main__":
  main()
