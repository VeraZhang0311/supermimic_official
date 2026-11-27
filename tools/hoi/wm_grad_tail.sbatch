#!/bin/bash
# Per-rollout WM gradient tail (tools/hoi/wm_grad_tail.py) of a checkpoint, from a refilled replay buffer.
#   sbatch --export=ALL,OUT=<dir>,CKPT=<dir>,RUN=<entity/project/id>[,SAMPLER=<run>/trainer_state.pt][,ARGS="--horizons 32"] \
#     tools/hoi/wm_grad_tail.sbatch
# Without SAMPLER a fresh reset sampler is first warmed on the checkpoint's own policy.
# Run it from the code copy it should use (T below); output and log go to $OUT.
#SBATCH --job-name=hoi-wmtail
#SBATCH --partition=batch
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40|l40s|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
set -euo pipefail
T=${T:-$SLURM_SUBMIT_DIR}
M=/mnt/projects/ll/tianzizh/hoi_teacher/supermimic
D=/mnt/projects/ll/tianzizh/hoi_teacher_data
TRAIN_LIB=${TRAIN_LIB:-$D/all_20261120_04}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/hoi-wmtail-$SLURM_JOB_ID.log") 2>&1
export PYTHONUNBUFFERED=1 PYTHONPATH=$T/src:$T
export TORCHINDUCTOR_CACHE_DIR=/mnt/projects/ll/tianzizh/.inductor_cache
DRV=$(grep -oE '[0-9]{3}\.[0-9.]+' /proc/driver/nvidia/version | head -1)
if [ "${DRV%%.*}" -ge 580 ]; then PY=$M/.venv/bin/python
else PY=$M/.venv-cu12/bin/python; export WARP_CACHE_PATH=/mnt/projects/ll/tianzizh/.warp_cache-cu12; fi
echo "[$(date)] job $SLURM_JOB_ID on $(hostname), driver $DRV, $PY, code $T"
md5sum "$CKPT"/*.pt > "$OUT/checkpoint.md5"
cp "$T/tools/hoi/wm_grad_tail.py" "$OUT/"
# Run in the background and forward Slurm's SIGTERM so a cancelled job stops cleanly.
$PY "$T/tools/hoi/wm_grad_tail.py" --wandb-run "$RUN" --train-lib "$TRAIN_LIB" --ckpt "$CKPT" \
  ${SAMPLER:+--sampler-state "$SAMPLER"} --out "$OUT" ${ARGS:-} \
  > >(grep --line-buffered -v -e "solver iterations limit reached" -e "To disable the print warning" -e "^Module ") 2>&1 &
pid=$!
trap 'kill -TERM $pid' TERM
rc=0
wait $pid || rc=$?
while kill -0 $pid 2>/dev/null; do wait $pid || rc=$?; done
echo "[$(date)] done (exit $rc)"
exit $rc
