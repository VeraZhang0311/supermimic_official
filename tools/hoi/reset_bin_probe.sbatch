#!/bin/bash
# Reset-bin probe (tools/hoi/reset_bin_probe.py) of a run's training start, once without and once with its
# protected evaluator built on EVAL_LIB, so a side effect of building the eval env on training would show.
#   sbatch --export=ALL,OUT=<dir>,RUN=<entity/project/id>,BINS=2784,2618,T=<code copy>[,EVAL_LIB=<lib>][,STATES=label=path,...] \
#     tools/hoi/reset_bin_probe.sbatch
# T is the code the run trained with (PYTHONPATH); the probe script itself is run from $OUT.
#SBATCH --job-name=hoi-binprobe
#SBATCH --partition=batch
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --constraint=l40|l40s|a40|a6000
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --no-requeue
set -euo pipefail
M=/mnt/projects/ll/tianzizh/hoi_teacher/supermimic
D=/mnt/projects/ll/tianzizh/hoi_teacher_data
TRAIN_LIB=${TRAIN_LIB:-$D/all_20261120_04}
mkdir -p "$OUT"
exec > >(tee -a "$OUT/hoi-binprobe-$SLURM_JOB_ID.log") 2>&1
export PYTHONUNBUFFERED=1 PYTHONPATH=$T/src:$T WANDB_MODE=${WANDB_MODE:-online}
export TORCHINDUCTOR_CACHE_DIR=/mnt/projects/ll/tianzizh/.inductor_cache
DRV=$(grep -oE '[0-9]{3}\.[0-9.]+' /proc/driver/nvidia/version | head -1)
if [ "${DRV%%.*}" -ge 580 ]; then PY=$M/.venv/bin/python
else PY=$M/.venv-cu12/bin/python; export WARP_CACHE_PATH=/mnt/projects/ll/tianzizh/.warp_cache-cu12; fi
echo "[$(date)] job $SLURM_JOB_ID on $(hostname), driver $DRV, $PY, code $T"
pid=
trap '[ -n "$pid" ] && kill -TERM $pid' TERM
rc=0
for mode in noeval ${EVAL_LIB:+eval}; do
  extra=()
  [ $mode = eval ] && extra=(--eval-lib "$EVAL_LIB")
  [ -n "${STATES:-}" ] && [ $mode = noeval ] && extra+=(--sampler-states "$STATES")
  echo "[$(date)] pass $mode ${extra[*]}"
  $PY "$OUT/reset_bin_probe.py" --wandb-run "$RUN" --train-lib "$TRAIN_LIB" --bins "$BINS" --out "$OUT/$mode" \
    ${ARGS:-} "${extra[@]}" \
    > >(grep --line-buffered -v -e "solver iterations limit reached" -e "To disable the print warning" -e "^Module ") 2>&1 &
  pid=$!
  wait $pid || rc=$?
  while kill -0 $pid 2>/dev/null; do wait $pid || rc=$?; done
  [ $rc -ne 0 ] && break
done
echo "[$(date)] done (exit $rc)"
exit $rc
