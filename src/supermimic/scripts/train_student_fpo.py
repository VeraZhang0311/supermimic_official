"""FPO++ fine-tuning of the DAgger flow-matching student (``supermimic.student.fpo``).

  python src/supermimic/scripts/train_student_fpo.py --train_library LIB --eval_library EVAL \
      --teacher.checkpoint .../eval_checkpoints/iter_003250 --init_student .../iter_027000/student.pt \
      --log_dir RUN_DIR [--max_iterations N --fpo.caps_weight W --fpo.teacher_weight W ...]

A ``--log_dir`` holding a ``trainer_state.pt`` resumes that run.
"""

from __future__ import annotations

import mjlab
import tyro

from supermimic.scripts.train_utils import setup_device
from supermimic.student.fpo import FpoRunner, FpoRunnerCfg


def main() -> None:
  cfg = tyro.cli(FpoRunnerCfg, config=mjlab.TYRO_FLAGS)
  device = setup_device(None)
  FpoRunner(cfg, device).run()


if __name__ == "__main__":
  main()
