#!/bin/bash
# Short end-to-end check of QF3 fine-tuning of the student on one GPU, W&B offline:
#   1. 10 iterations at 512 worlds x 4 steps, 2 x 1024-row actor steps, the starting student
#      evaluated in all three modes first and again at iteration 8;
#   2. a resume of that run to iteration 12;
#   3. the full-size iteration (4096 worlds, the defaults) for 4 iterations, no evaluation:
#      time and memory.
#   sbatch -p batch -q normal --gres=gpu:l40s:1 tools/hoi/smoke_student_qf3.sbatch [extra args...]
# (a bare gpu:1 can land on an A10 or a driver-525 2080 Ti, which this torch cannot use)
#SBATCH --job-name=hoi-student-qf3-smoke
#SBATCH --account=liu-account
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=%x-%j.log
#SBATCH --no-requeue
set -euo pipefail
P=/mnt/projects/ll/tianzizh
D=$P/hoi_teacher_data
VENV_ROOT=${VENV_ROOT:-$P/hoi_teacher/supermimic}
TEACHER=${TEACHER:-$P/hoi_teacher/supermimic_simref/logs/SuperMimic-HOI-G1/slurm-1575265/eval_checkpoints/iter_003250}
INIT_STUDENT=${INIT_STUDENT:-$P/hoi_teacher/supermimic_dagger/logs/SuperMimic-HOI-G1-student/v3e_scratch_20261130/eval_checkpoints/iter_027000/student.pt}
cd "${SLURM_SUBMIT_DIR:?submit from the code checkout}"
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src:$PWD WANDB_MODE=offline
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$P/.inductor_cache}
# Temporary files (triton writes its kernels there) on project storage: some nodes' /tmp is full.
export TMPDIR=$P/.tmp/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
DRV=$(grep -oE '[0-9]{3}\.[0-9.]+' /proc/driver/nvidia/version | head -1)
if [ "${DRV%%.*}" -ge 580 ]; then PY=$VENV_ROOT/.venv/bin/python
else PY=$VENV_ROOT/.venv-cu12/bin/python; export WARP_CACHE_PATH=$P/.warp_cache-cu12; fi
echo "[$(date)] $(hostname), driver $DRV, $PY"
nvidia-smi -L
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 \
  >> "${SLURM_JOB_NAME}-${SLURM_JOB_ID}-gpu.csv" &
RUN_DIR=logs/SuperMimic-HOI-G1-student-qf3/smoke-$SLURM_JOB_ID
BASE=(src/supermimic/scripts/train_student_qf3.py --train_library $D/simref_all_20261127_02
  --teacher.checkpoint "$TEACHER" --init_student "$INIT_STUDENT" --run_name student-qf3-smoke --wandb_mode offline)
ARGS=("${BASE[@]}" --eval_library $D/simref_eval_20261127_02 --log_dir "$RUN_DIR"
  --num_envs 512 --qf3.batch_size 1024 --qf3.chunk_size 512 --log_interval 2 --save_interval 5
  --eval_interval 8 --monitor_samples 4 "$@")
$PY "${ARGS[@]}" --max_iterations 10
$PY "${ARGS[@]}" --max_iterations 12 | tee "$RUN_DIR/resume.log"
grep -q "resuming .* at iteration 10" "$RUN_DIR/resume.log"
echo "[$(date)] small runs passed; full-size timing"
$PY "${BASE[@]}" --log_dir "$RUN_DIR-full" --log_interval 1 --max_iterations 4 "$@"
echo "[$(date)] smoke passed"
