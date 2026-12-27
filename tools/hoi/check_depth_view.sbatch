#!/bin/bash
# The depth student's camera against CPU mj_ray and a rendered depth/segmentation image
# (tools/hoi/check_depth_view.py), on the eval library with the DAgger teacher:
#   sbatch -p batch -q normal --gres=gpu:l40s:1 tools/hoi/check_depth_view.sbatch [extra args...]
#SBATCH --job-name=hoi-depth-view
#SBATCH --account=liu-account
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.log
#SBATCH --no-requeue
set -euo pipefail
P=/mnt/projects/ll/tianzizh
D=$P/hoi_teacher_data
VENV_ROOT=${VENV_ROOT:-$P/hoi_teacher/supermimic}
TEACHER=${TEACHER:-$P/hoi_teacher/supermimic_simref/logs/SuperMimic-HOI-G1/slurm-1575265/eval_checkpoints/iter_003250}
cd "${SLURM_SUBMIT_DIR:?submit from the code checkout}"
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src:$PWD WANDB_MODE=offline MUJOCO_GL=${MUJOCO_GL:-egl}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$P/.inductor_cache}
export TMPDIR=$P/.tmp/$SLURM_JOB_ID
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
DRV=$(grep -oE '[0-9]{3}\.[0-9.]+' /proc/driver/nvidia/version | head -1)
if [ "${DRV%%.*}" -ge 580 ]; then PY=$VENV_ROOT/.venv/bin/python
else PY=$VENV_ROOT/.venv-cu12/bin/python; export WARP_CACHE_PATH=$P/.warp_cache-cu12; fi
echo "[$(date)] $(hostname), driver $DRV, $PY"
$PY tools/hoi/check_depth_view.py --library $D/simref_eval_20261127_02 --teacher "$TEACHER" \
  --out renders/depth_view_$SLURM_JOB_ID "$@"
echo "[$(date)] done"
