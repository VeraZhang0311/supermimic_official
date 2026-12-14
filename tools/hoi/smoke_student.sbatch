#!/bin/bash
# Short end-to-end check of the DAgger student on one GPU, W&B offline:
#   1. 40 iterations at 512 worlds (the teacher plays the eval harness first,
#      the trained modes are evaluated at iteration 30);
#   2. a resume of that run to iteration 50;
#   3. a resumed run stopped by SIGTERM, which must save its trainer state.
#   sbatch -p batch -q normal --gres=gpu:l40s:1 tools/hoi/smoke_student.sbatch [extra args...]
# (a bare gpu:1 can land on an A10 or a driver-525 2080 Ti, which this torch cannot use)
#SBATCH --job-name=hoi-student-smoke
#SBATCH --account=liu-account
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.log
#SBATCH --no-requeue
set -euo pipefail
P=/mnt/projects/ll/tianzizh
D=$P/hoi_teacher_data
VENV_ROOT=${VENV_ROOT:-$P/hoi_teacher/supermimic}
TEACHER=${TEACHER:-$P/hoi_teacher/supermimic_simref/logs/SuperMimic-HOI-G1/slurm-1575265/eval_checkpoints/iter_003250}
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
RUN_DIR=logs/SuperMimic-HOI-G1-student/smoke-$SLURM_JOB_ID
ARGS=(src/supermimic/scripts/train_student.py --train_library $D/simref_all_20261127_02
  --eval_library $D/simref_eval_20261127_02 --teacher.checkpoint "$TEACHER" --log_dir "$RUN_DIR"
  --num_envs 512 --batch_size 2048 --minibatch_size 1024 --replay_capacity 16384 --beta_iterations 20
  --lr_warmup_updates 20 --norm_freeze_iteration 20 --log_interval 5 --save_interval 10 --eval_interval 30
  --run_name student-smoke --wandb_mode offline "$@")
$PY "${ARGS[@]}" --max_iterations 40
$PY "${ARGS[@]}" --max_iterations 50 | tee "$RUN_DIR/resume.log"
grep -q "resuming .* at iteration 40" "$RUN_DIR/resume.log"
$PY "${ARGS[@]}" --max_iterations 100000 > "$RUN_DIR/sigterm.log" 2>&1 &
pid=$!
until grep -q "\[TRAIN\] it 60 " "$RUN_DIR/sigterm.log" || ! kill -0 $pid 2>/dev/null; do sleep 5; done
kill -TERM $pid
status=0
wait $pid || status=$?
cat "$RUN_DIR/sigterm.log"
grep -q "SIGTERM: saved" "$RUN_DIR/sigterm.log" && [ $status = 0 ]
echo "[$(date)] smoke passed"
