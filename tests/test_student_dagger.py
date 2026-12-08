"""DAgger runner pieces that need no env (the runner itself is covered by the smoke job)."""

from __future__ import annotations

from dataclasses import asdict, replace

import pytest
import torch


def test_init_student_loads_the_saved_weights_and_checks_inputs(tmp_path):
  pytest.importorskip("mjlab")
  from supermimic.student.condition import StudentInputsCfg
  from supermimic.student.dagger import INPUT_KEYS, load_init_student
  from tests.test_student_model import init_model, small_cfg

  mcfg = small_cfg()
  student = init_model(mcfg)
  inputs = StudentInputsCfg()
  path = tmp_path / "student.pt"
  payload = {"model": student.state_dict(), "model_cfg": asdict(mcfg), "inputs_cfg": asdict(inputs), "iteration": 7}
  torch.save(payload, path)

  loaded, saved = load_init_student(path, inputs, "cpu")
  assert saved["iteration"] == 7
  assert asdict(loaded.cfg) == asdict(mcfg)
  want = student.state_dict()
  got = loaded.state_dict()
  assert want.keys() == got.keys()
  for key in want:
    assert torch.equal(want[key], got[key]), key

  assert "keyframe_history" in INPUT_KEYS
  other = replace(inputs, keyframe_history=inputs.keyframe_history + 1)
  with pytest.raises(ValueError, match="keyframe_history"):
    load_init_student(path, other, "cpu")
