#!/bin/bash
# Object start-offset / yaw / mass diagnostics of the DAgger student (and the teacher) on one GPU.
#
#   sbatch [--gres=gpu:<type>:1] tools/hoi/eval_object_perturb.sbatch OUT.jsonl [extra eval_object_perturb.py run args...]
#
# Submit from the code checkout (its src/ is put on PYTHONPATH); the Python
# environment is the shared supermimic venv ($VENV_ROOT/.venv, or .venv-cu12 on
# drivers below 580). Defaults: teacher iter_003250 of the simref fine-tune
# ($TEACHER), student iter_027000 ($STUDENT), train simref_all_20261127_02, evaluate
# simref_eval_20261127_02. A requeued job skips the evaluations already in OUT.
#SBATCH --job-name=hoi-object-perturb
#SBATCH --partition=batch
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --output=%x-%j.log
#SBATCH --open-mode=append
#SBATCH --requeue

set -euo pipefail
pid=
trap 'echo "[$(date)] SIGTERM: forwarding to eval_object_perturb.py"; [ -n "$pid" ] && kill -TERM $pid 2>/dev/null; true' TERM
OUT=${1:?usage: sbatch eval_object_perturb.sbatch OUT.jsonl [args...]}
shift
P=/mnt/projects/ll/tianzizh
D=$P/hoi_teacher_data
VENV_ROOT=${VENV_ROOT:-$P/hoi_teacher/supermimic}
TEACHER=${TEACHER:-$P/hoi_teacher/supermimic_simref/logs/SuperMimic-HOI-G1/slurm-1575265/eval_checkpoints/iter_003250}
STUDENT=${STUDENT:-$P/hoi_teacher/supermimic_dagger/logs/SuperMimic-HOI-G1-student/v3e_scratch_20261130/eval_checkpoints/iter_027000/student.pt}
TRAIN_LIB=${TRAIN_LIB:-$D/simref_all_20261127_02}
EVAL_LIB=${EVAL_LIB:-$D/simref_eval_20261127_02}
cd "${SLURM_SUBMIT_DIR:?submit from the code checkout}"
export PYTHONUNBUFFERED=1 PYTHONPATH=$PWD/src:$PWD
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$P/.inductor_cache}
export TMPDIR=$P/.tmp/$SLURM_JOB_ID-${SLURM_RESTART_COUNT:-0}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
DRV=$(grep -oE '[0-9]{3}\.[0-9.]+' /proc/driver/nvidia/version | head -1)
if [ "${DRV%%.*}" -ge 580 ]; then PY=$VENV_ROOT/.venv/bin/python
else PY=$VENV_ROOT/.venv-cu12/bin/python; export WARP_CACHE_PATH=$P/.warp_cache-cu12; fi
echo "[$(date)] start $((${SLURM_RESTART_COUNT:-0} + 1)) on $(hostname), driver $DRV, $PY, out $OUT"
nvidia-smi -L
$PY -c "import socket, sys, torch; torch.cuda.is_available() or sys.exit(f'no usable CUDA on {socket.gethostname()}'); torch.zeros(1, device='cuda')"
$PY tools/hoi/eval_object_perturb.py run \
  --train-lib "$TRAIN_LIB" --eval-lib "$EVAL_LIB" --teacher "$TEACHER" --student "$STUDENT" --out "$OUT" "$@" &
pid=$!
status=0
wait $pid || status=$?  # returns early when the trap runs
while kill -0 $pid 2>/dev/null; do status=0; wait $pid || status=$?; done
echo "[$(date)] eval_object_perturb.py exited with $status"
exit $status
