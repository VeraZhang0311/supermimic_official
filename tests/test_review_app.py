"""tools/hoi/review_app/review.py: prepare a review directory, record decisions, export, serve ranges."""

import csv
import io
import json
import shutil
import sys
import threading
import urllib.request
from argparse import Namespace
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "hoi" / "review_app"))
import review as R  # noqa: E402

CLIPS = [  # name, dataset, scored, both, phc, fell
  ("omomo/unitree_g1/sub1_largebox_001", "hoi_retarget", 1, 1, 1, 0),
  ("omomo/unitree_g1/sub2_woodchair_002", "hoi_retarget", 1, 0, 1, 0),
  ("sub3_suitcase_003#0", "ultra", 1, 0, 0, 1),
  ("omomo/unitree_g1/sub10_whitechair_067#0", "hoi_retarget", 0, 0, 0, 0),
]


def make_rollout(tmp: Path, render=(1, 2)) -> tuple[Path, Path]:
  rollout, videos = tmp / "rollout", tmp / "videos"
  rollout.mkdir()
  videos.mkdir()
  rows, verdicts = [], []
  for i, (name, ds, scored, both, phc, fell) in enumerate(CLIPS):
    obj = name.split("_")[-2] if "#" not in name else name.split("_")[1]
    rows.append({
      "name": name, "file": f"clips/{ds}__{name.replace('/', '__')}.npz", "dataset": ds, "clip": name.split("#")[0],
      "split": "eval" if i == 1 else "train", "trimmed": int("#" in name), "object": obj, "variant": f"{obj}_v0",
      "contact": "hand", "ref_frames": 100, "start_frame": 0, "sim_frames": 100 if scored else 1, "scored": scored,
      "failed": int(scored and not both), "body_and_object_pose_pass": both, "phc_pass": phc, "object_pose_pass": both,
      "fell": fell, "diverged": 0, "first_fail_s": "" if both or not scored else 1.25, "body_err_m_mean": 0.1,
      "object_pos_err_m_mean": 0.2, "object_ori_err_deg_mean": 9.0,
    })  # fmt: skip
    verdicts.append({
      "clip": f"{ds}:{name}", "type": obj, "kind": "hand", "seconds": 2.0, "scored": bool(scored),
      "body_and_object_pose_pass": bool(both), "phc_pass": bool(phc), "object_pose_pass": bool(both),
      "fell": bool(fell), "first_fail_s": None if both or not scored else 1.25, "fall_s": 1.5 if fell else None,
      "body_err_m/mean": 0.1, "object_pos_err_m/mean": float("inf") if not scored else 0.2,
    })  # fmt: skip
  with open(rollout / "clips.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
  (rollout / "eval.json").write_text(json.dumps({
    "run_dir": "run", "wandb_run": "e/p/r", "eval_lib": "lib", "physics": "hw3",
    "scalars": {"Eval/all/clips": 4.0}, "clips": verdicts,
  }))  # fmt: skip
  (rollout / "physics.json").write_text(json.dumps({"eval": {"body_fail_m": 0.5}}))
  for order, i in enumerate(render):
    name = f"{verdicts[i]['type']}_fail_{CLIPS[i][0].split('/')[-1]}"
    (videos / f"{name}.mp4").write_bytes(bytes(range(256)) * 4)
    (videos / f"{name}_0000.jpg").write_bytes(b"jpg")
    (videos / f"{name}.render.json").write_text(json.dumps({
      **verdicts[i], "name": name, "frames": 99, "video": f"{name}.mp4", "fk_max_error_m": 1e-4, "order": order,
    }))  # fmt: skip
  return rollout, videos


def prepared(tmp: Path, **kw) -> Path:
  rollout, videos = make_rollout(tmp, **kw)
  data = tmp / "data"
  R.prepare(Namespace(rollout=rollout, videos=videos, out=data, title="t", allow_missing=False))
  shutil.copytree(videos, data / "videos")
  return data


def test_prepare_joins_verdicts_and_videos(tmp_path):
  data = prepared(tmp_path)
  doc = json.loads((data / "clips.json").read_text(encoding="utf-8"))
  c = {x["name"]: x for x in doc["clips"]}
  assert [x["verdict"] for x in doc["clips"]] == ["pass", "fail", "fail", "unscored"]
  assert doc["meta"]["counts"] == {"pass": 1, "fail": 2, "unscored": 1}
  assert c["sub3_suitcase_003#0"]["video"] == "suitcase_fail_sub3_suitcase_003#0.mp4"
  assert c["sub3_suitcase_003#0"]["stills"] == ["suitcase_fail_sub3_suitcase_003#0_0000.jpg"]
  assert c["sub3_suitcase_003#0"]["fell"] and not c["sub3_suitcase_003#0"]["phc_pass"]
  assert "video" not in c["omomo/unitree_g1/sub1_largebox_001"]
  # inf (an unscored clip's error) is written as null, so clips.json stays valid JSON
  assert c["omomo/unitree_g1/sub10_whitechair_067#0"]["metrics"]["object_pos_err_m/mean"] is None
  assert doc["meta"]["thresholds"] == {"body_fail_m": 0.5}


def test_prepare_refuses_a_failed_clip_without_video(tmp_path):
  rollout, videos = make_rollout(tmp_path, render=(1,))
  with pytest.raises(SystemExit, match="no video"):
    R.prepare(Namespace(rollout=rollout, videos=videos, out=tmp_path / "d", title="t", allow_missing=False))


def test_decisions_persist_and_export(tmp_path):
  data = prepared(tmp_path)
  s = R.Store(data)
  wood, suit = "hoi_retarget:omomo/unitree_g1/sub2_woodchair_002", "ultra:sub3_suitcase_003#0"
  s.set(wood, {"decision": "keep", "note": " 只是轻微滑落 "})
  s.set(suit, {"decision": "drop"})
  s.set(suit, {"note": "摔了"})  # a note alone keeps the decision
  with pytest.raises(ValueError):
    s.set("hoi_retarget:omomo/unitree_g1/sub1_largebox_001", {"decision": "drop"})  # passed: not reviewed
  with pytest.raises(ValueError):
    s.set(wood, {"decision": "maybe"})
  with pytest.raises(KeyError):
    s.set("nope", {"decision": "keep"})
  s2 = R.Store(data)  # reloaded from decisions.json
  assert s2.decisions[wood]["decision"] == "keep" and s2.decisions[wood]["note"] == "只是轻微滑落"
  assert s2.decisions[suit]["decision"] == "drop" and s2.decisions[suit]["note"] == "摔了"
  body, path = s2.export_csv()
  assert body.startswith(b"\xef\xbb\xbf") and path.read_bytes() == body
  rows = list(csv.DictReader(io.StringIO(body.decode("utf-8-sig"))))
  assert [(r["verdict"], r["decision"], r["decided_by"]) for r in rows] == [
    ("pass", "keep", "auto_pass"),
    ("fail", "keep", "review"),
    ("fail", "drop", "review"),
    ("unscored", "drop", "auto_unscored"),
  ]
  assert rows[1]["note"] == "只是轻微滑落" and rows[1]["reviewed_at"]
  assert list(rows[0]) == list(R.EXPORT_FIELDS)
  s2.set(wood, {"decision": None, "note": ""})  # cleared entirely
  assert wood not in R.Store(data).decisions
  assert [r["decision"] for r in s2.export_rows()][1] == "undecided"


def test_server_ranges_and_api(tmp_path):
  data = prepared(tmp_path)
  R.Handler.store = R.Store(data)
  httpd = ThreadingHTTPServer(("127.0.0.1", 0), R.Handler)
  threading.Thread(target=httpd.serve_forever, daemon=True).start()
  base = f"http://127.0.0.1:{httpd.server_address[1]}"
  try:
    video = "/videos/" + urllib.request.quote("suitcase_fail_sub3_suitcase_003#0.mp4")
    full = urllib.request.urlopen(base + video).read()
    assert len(full) == 1024
    r = urllib.request.urlopen(urllib.request.Request(base + video, headers={"Range": "bytes=10-19"}))
    assert r.status == 206 and r.headers["Content-Range"] == "bytes 10-19/1024" and r.read() == full[10:20]
    r = urllib.request.urlopen(urllib.request.Request(base + video, headers={"Range": "bytes=-4"}))
    assert r.read() == full[-4:]
    r = urllib.request.urlopen(urllib.request.Request(base + video, headers={"Range": "bytes=1000-"}))
    assert r.read() == full[1000:]
    with pytest.raises(urllib.error.HTTPError) as e:
      urllib.request.urlopen(base + "/videos/..%2Fclips.json")
    assert e.value.code == 404
    st = json.loads(urllib.request.urlopen(base + "/api/state").read())
    assert len(st["clips"]) == 4 and st["decisions"] == {}
    req = urllib.request.Request(base + "/api/decision", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"clip": "ultra:sub3_suitcase_003#0", "decision": "drop"}).encode())  # fmt: skip
    assert json.loads(urllib.request.urlopen(req).read())["decision"] == "drop"
    bad = urllib.request.Request(base + "/api/decision", method="POST", data=b'{"clip": "x", "decision": "keep"}')
    with pytest.raises(urllib.error.HTTPError) as e:
      urllib.request.urlopen(bad)
    assert e.value.code == 400
    r = urllib.request.urlopen(base + "/api/export.csv")
    assert r.headers["X-Saved-To"].startswith("review_") and (data / r.headers["X-Saved-To"]).exists()
    assert b"ultra:sub3_suitcase_003#0" in r.read()
  finally:
    httpd.shutdown()
