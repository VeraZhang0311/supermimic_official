"""QF3 fine-tuning of the DAgger flow-matching student with the teacher's world model as the
critic (``supermimic.student.qf3``).

  python src/supermimic/scripts/train_student_qf3.py --train_library LIB --eval_library EVAL \
      --teacher.checkpoint .../eval_checkpoints/iter_003250 --init_student .../iter_027000/student.pt \
      --log_dir RUN_DIR [--max_iterations N --qf3.clip_alpha A --qf3.fm_weight L --wm_q.horizon H ...]

A ``--log_dir`` holding a ``trainer_state.pt`` resumes that run.
"""

from __future__ import annotations

import mjlab
import tyro

from supermimic.scripts.train_utils import setup_device
from supermimic.student.qf3 import Qf3Runner, Qf3RunnerCfg


def main() -> None:
  cfg = tyro.cli(Qf3RunnerCfg, config=mjlab.TYRO_FLAGS)
  device = setup_device(None)
  Qf3Runner(cfg, device).run()


if __name__ == "__main__":
  main()
