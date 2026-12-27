#!/bin/bash
# Locomotion teacher (SuperMimic-Loco-G1) on BONES-SEED walking, turning and standing
# (tools/hoi/build_loco_library.py), hw3 robot physics with mjlab's action contract as the
# HOI teacher. In one allocation:
#   1. unless $RUN_DIR/smoke_passed exists, a smoke test at the full 4096 worlds, W&B offline:
#      300 steps with one evaluation, then a resume that must save its state on SIGTERM.
#      If it fails the job ends and nothing is trained;
#   2. with $TAKE_JOB: cancel that job (it saves trainer_state.pt) and wait until it is gone,
#      so only one job ever trains in $RUN_DIR;
#   3. the training, which continues from $RUN_DIR/trainer_state.pt if there is one. A
#      preempted job is requeued and continues the same way.
#   sbatch --export=ALL,RUN_DIR=<log dir>[,TAKE_JOB=<job id>] tools/hoi/train_loco.sbatch --runner.run_name <name>
#SBATCH --job-name=loco-teacher
#SBATCH --account=liu-account
#SBATCH --partition=liu-compute
#SBATCH --qos=ll-med
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=3-00:00:00
#SBATCH --output=%x-%j.log
#SBATCH --open-mode=append
#SBATCH --requeue
set -euo pipefail
: "${RUN_DIR:?}"
# Slurm's SIGTERM reaches only this shell: forward it to train.py, which saves its state.
pid=
trap 'echo "[$(date)] SIGTERM: forwarding to train.py"; [ -n "$pid" ] && kill -TERM $pid 2>/dev/null; true' TERM
P=/mnt/projects/ll/tianzizh
D=$P/hoi_teacher_data
LIBRARY=${LIBRARY:-$D/loco_train_20261227_01}
EVAL_LIBRARY=${EVAL_LIBRARY:-$D/loco_eval_20261227_01}
VENV_ROOT=${VENV_ROOT:-$P/hoi_teacher/supermimic}
cd "${SLURM_SUBMIT_DIR:?submit from the code checkout}"
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src:$PWD
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$P/.inductor_cache}
# Temporary files on project storage: some nodes' /tmp is full.
export TMPDIR=$P/.tmp/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
mkdir -p "$TMPDIR" "$RUN_DIR"
DRV=$(grep -oE '[0-9]{3}\.[0-9.]+' /proc/driver/nvidia/version | head -1)
if [ "${DRV%%.*}" -ge 580 ]; then PY=$VENV_ROOT/.venv/bin/python
else PY=$VENV_ROOT/.venv-cu12/bin/python; export WARP_CACHE_PATH=$P/.warp_cache-cu12; fi
note() { echo "[$(date)] job $SLURM_JOB_ID on $(hostname): $*" | tee -a "$RUN_DIR/launch.log"; }
note "start $((${SLURM_RESTART_COUNT:-0} + 1)), driver $DRV, $PY"
nvidia-smi -L
$PY -c "import socket, sys, torch; torch.cuda.is_available() or sys.exit(f'no usable CUDA on {socket.gethostname()}'); torch.zeros(1, device='cuda')"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 60 >> "$SLURM_JOB_NAME-$SLURM_JOB_ID-gpu.csv" &
smi=$!
trap 'kill $smi 2>/dev/null; rm -rf "$TMPDIR"' EXIT
ARGS=(src/supermimic/scripts/train.py SuperMimic-Loco-G1 --motion_file "$LIBRARY" --num_envs 4096
  --runner.wandb_project supermimic_gmt --runner.eval_motion_file "$EVAL_LIBRARY"
  --runner.hoi_physics hw3 --runner.hoi_action_contract mjlab)

if [ ! -e "$RUN_DIR/smoke_passed" ]; then
  SMOKE=logs/SuperMimic-Loco-G1/smoke-$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
  mkdir -p "$SMOKE"
  S=("${ARGS[@]}" --runner.run_name loco-smoke --runner.log_dir "$SMOKE" --runner.save_interval 100
    --runner.wm_warmup_updates 20 --runner.eval_interval 20)
  ok=1
  WANDB_MODE=offline $PY "${S[@]}" --runner.max_iterations 300 > "$SMOKE/train.log" 2>&1 || ok=0
  grep -q '\[EVAL\] iteration 20: pass rate' "$SMOKE/train.log" || ok=0
  if [ $ok = 1 ]; then
    WANDB_MODE=offline $PY "${S[@]}" --runner.max_iterations 100000 > "$SMOKE/resume.log" 2>&1 &
    pid=$!
    until grep -q 'Learning iteration 35/' "$SMOKE/resume.log" || ! kill -0 $pid 2>/dev/null; do sleep 5; done
    kill -TERM $pid 2>/dev/null || true
    status=0
    wait $pid || status=$?
    pid=
    [ $status = 0 ] && grep -q Resuming "$SMOKE/resume.log" && grep -q 'SIGTERM: saved' "$SMOKE/resume.log" || ok=0
  fi
  if [ $ok != 1 ]; then
    tail -n 60 "$SMOKE"/*.log
    note "SMOKE FAILED, see $SMOKE: not training"
    exit 1
  fi
  touch "$RUN_DIR/smoke_passed"
  note "smoke passed, $SMOKE"
fi
if [ -n "${TAKE_JOB:-}" ] && squeue -h -j "$TAKE_JOB" 2>/dev/null | grep -q .; then
  note "taking the run over from $TAKE_JOB ($(squeue -h -j "$TAKE_JOB" -o '%T %N' 2>/dev/null | head -1))"
  scancel "$TAKE_JOB"
  while squeue -h -j "$TAKE_JOB" 2>/dev/null | grep -q .; do sleep 5; done
fi
[ -e "$RUN_DIR/code.md5" ] || (find src tools tests -name '*.py' | sort | xargs md5sum > "$RUN_DIR/code.md5")
note "training"
# max_iterations counts env steps, 10 per logged iteration: evaluated up to iteration 5000.
$PY "${ARGS[@]}" --runner.log_dir "$RUN_DIR" --runner.save_interval 1000 --runner.eval_interval 250 \
  --runner.keep_eval_checkpoints True --runner.max_iterations 50010 "$@" &
pid=$!
status=0
wait $pid || status=$?  # returns early when the trap runs
while kill -0 $pid 2>/dev/null; do status=0; wait $pid || status=$?; done
note "train.py exited with $status"
exit $status
