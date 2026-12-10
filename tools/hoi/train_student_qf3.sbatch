#!/bin/bash
# QF3 fine-tuning of the DAgger flow-matching student (teacher world model as the critic) on one L40.
#
#   sbatch tools/hoi/train_student_qf3.sbatch [extra train_student_qf3.py args...]
#
# Submit from the code checkout (its src/ is put on PYTHONPATH); the Python
# environment is the shared supermimic venv ($VENV_ROOT/.venv, or .venv-cu12 on
# drivers below 580). Defaults: train simref_all_20261127_02, evaluate
# simref_eval_20261127_02, teacher (labels, world_model.pt and critic.pt: Q_WM) iter_003250 of the simref
# fine-tune, start from the DAgger student iter_027000 ($INIT_STUDENT). Checkpoints
# go to $RUN_DIR (default logs/SuperMimic-HOI-G1-student-qf3/slurm-<job id>). A preempted
# job is requeued and continues from $RUN_DIR/trainer_state.pt (written every
# save_interval iterations and on SIGTERM); to continue a run in a new job, submit
# with --export=ALL,RUN_DIR=<its log dir>.
#SBATCH --job-name=hoi-student-qf3
#SBATCH --account=liu-account
#SBATCH --partition=liu-compute
#SBATCH --qos=ll-med
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=7-00:00:00
#SBATCH --output=%x-%j.log
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail
# Slurm's SIGTERM reaches only this shell: forward it to python, which saves its state.
pid=
trap 'echo "[$(date)] SIGTERM: forwarding to train_student_qf3.py"; [ -n "$pid" ] && kill -TERM $pid 2>/dev/null; true' TERM
P=/mnt/projects/ll/tianzizh
D=$P/hoi_teacher_data
VENV_ROOT=${VENV_ROOT:-$P/hoi_teacher/supermimic}
TEACHER=${TEACHER:-$P/hoi_teacher/supermimic_simref/logs/SuperMimic-HOI-G1/slurm-1575265/eval_checkpoints/iter_003250}
TRAIN_LIB=${TRAIN_LIB:-$D/simref_all_20261127_02}
EVAL_LIB=${EVAL_LIB:-$D/simref_eval_20261127_02}
INIT_STUDENT=${INIT_STUDENT:-$P/hoi_teacher/supermimic_dagger/logs/SuperMimic-HOI-G1-student/v3e_scratch_20261130/eval_checkpoints/iter_027000/student.pt}
cd "${SLURM_SUBMIT_DIR:?submit from the code checkout}"
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src:$PWD
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$P/.inductor_cache}
# Temporary files (triton writes its kernels there) on project storage: some nodes' /tmp is full.
export TMPDIR=$P/.tmp/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
DRV=$(grep -oE '[0-9]{3}\.[0-9.]+' /proc/driver/nvidia/version | head -1)
if [ "${DRV%%.*}" -ge 580 ]; then PY=$VENV_ROOT/.venv/bin/python
else PY=$VENV_ROOT/.venv-cu12/bin/python; export WARP_CACHE_PATH=$P/.warp_cache-cu12; fi
RUN_DIR=${RUN_DIR:-logs/SuperMimic-HOI-G1-student-qf3/slurm-$SLURM_JOB_ID}
echo "[$(date)] start $((${SLURM_RESTART_COUNT:-0} + 1)) on $(hostname), driver $DRV, $PY, run dir $PWD/$RUN_DIR"
nvidia-smi -L
$PY -c "import socket, sys, torch; torch.cuda.is_available() or sys.exit(f'no usable CUDA on {socket.gethostname()}'); torch.zeros(1, device='cuda')"
mkdir -p "$RUN_DIR"
# code.md5: the code of the first start; later starts (resumes) get their own file.
md5=$RUN_DIR/code.md5
[ -e "$md5" ] && md5=$RUN_DIR/code-$SLURM_JOB_ID-$((${SLURM_RESTART_COUNT:-0} + 1)).md5
find src tools tests -name '*.py' | sort | xargs md5sum > "$md5"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 60 \
  >> "${SLURM_JOB_NAME}-${SLURM_JOB_ID}-gpu.csv" &
$PY src/supermimic/scripts/train_student_qf3.py \
  --train_library "$TRAIN_LIB" \
  --eval_library "$EVAL_LIB" \
  --teacher.checkpoint "$TEACHER" \
  --init_student "$INIT_STUDENT" \
  --log_dir "$RUN_DIR" \
  "$@" &
pid=$!
status=0
wait $pid || status=$?  # returns early when the trap runs
while kill -0 $pid 2>/dev/null; do status=0; wait $pid || status=$?; done
echo "[$(date)] train_student_qf3.py exited with $status"
exit $status
