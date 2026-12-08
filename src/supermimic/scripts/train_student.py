"""DAgger-distill the HOI teacher into the flow-matching student (``supermimic.student``).

  python src/supermimic/scripts/train_student.py --train_library LIB --eval_library EVAL \
      --teacher.checkpoint .../eval_checkpoints/iter_003250 --log_dir RUN_DIR [--max_iterations N ...]

A ``--log_dir`` holding a ``trainer_state.pt`` resumes that run. ``--init_student
.../iter_027000/student.pt`` continues a finished student in a new run (fresh optimizer and
replay, normalizers kept), e.g. at a lower ``--lr`` with ``--beta_iterations 0``.
"""

from __future__ import annotations

import mjlab
import tyro

from supermimic.scripts.train_utils import setup_device
from supermimic.student.dagger import DaggerCfg, DaggerRunner


def main() -> None:
  cfg = tyro.cli(DaggerCfg, config=mjlab.TYRO_FLAGS)
  device = setup_device(None)
  DaggerRunner(cfg, device).run()


if __name__ == "__main__":
  main()
