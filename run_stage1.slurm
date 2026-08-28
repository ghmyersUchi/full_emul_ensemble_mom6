#!/bin/bash
#SBATCH --job-name=mom6_stage1
#SBATCH --clusters=c5
#SBATCH -n 80
#SBATCH --qos=normal
#SBATCH --partition=batch
#SBATCH --time=10:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --account=gfdl_o
#
# STAGE 1 of the 2-stage ensemble: ice-sheet-only spin-up on the randomized
# bed (fits in one job; ~3-4 h observed), then PREPARE the persistent stage-2
# work directory on GPFS that run_stage2.slurm will run/requeue in.
#
# submit:
#   mkdir -p logs
#   jidEns=$(sbatch -M c5 --array=0-49 run_stage1.slurm | awk '{print $4}')
#   sbatch -M c5 --array=0-49 --dependency=aftercorr:$jidEns run_stage2.slurm
# (aftercorr: each stage-2 array task starts when the SAME index of stage 1
#  completes successfully)

set -euo pipefail

export KMP_STACKSIZE=512m
export NC_BLKSZ=1M
export F_UFMTENDIAN=big
export FI_VERBS_PREFER_XRC=0

ENSROOT=/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/full_ensemble

# ---- python environment ----
PYTHON_MODULE=""                          # e.g. "python/3.11" ; "" = skip
PYENV=$ENSROOT/pyenv
[ -n "$PYTHON_MODULE" ] && module load "$PYTHON_MODULE"
[ -f "$PYENV/bin/activate" ] && source "$PYENV/bin/activate"
python3 -c "import numpy, netCDF4" || {
    echo "ERROR: python3 lacks numpy/netCDF4 -- build the venv" >&2; exit 1; }

TEMPLATE_ICE=$ENSROOT/reference_mom6_ice_only_compile
TEMPLATE_CPL=$ENSROOT/reference_mom6_compile
OUTROOT=$ENSROOT/output
WORKROOT=$ENSROOT/work                 # persistent stage-2 run dirs live here
PARAMS_CSV=$ENSROOT/ensemble_params.csv
PREP_SCRIPT=$ENSROOT/prepare_member.py
INIT_SCRIPT=$ENSROOT/make_ice_init.py
EXE_NAME=MOM6
BED_FILENAME=MISOMIP_IS_random_bed.nc
STEADY_TEMPLATE=MISMIP_shelf_steady.nc
STEADY_FINAL=MISMIP_shelf_steady_ICE_ONLY_FINAL.nc

STAGE1_DAYS=3650000                    # 10000 yr ice-only spin-up
STAGE1_NTASKS=$SLURM_NTASKS            # LAYOUT = 10, 8 -> 80

# ---- node-local scratch for the (single-job) stage-1 run ----
RUNDIR=${SLURM_TMPDIR:-/tmp/${USER}_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}}
S1=$RUNDIR/stage1_ice_only
mkdir -p "$S1"

save_debug() {
    FDEST="$OUTROOT/failed/task_${SLURM_ARRAY_TASK_ID}_job${SLURM_JOB_ID}"
    mkdir -p "$FDEST/stage1_ice_only"
    cp "$S1"/ocean.stats* "$S1"/ice_shelf.stats "$S1"/logfile* "$S1"/warnfile* \
       "$S1"/MOM_override "$S1"/MOM_parameter_doc.short "$S1"/bed_params.json \
       "$S1"/*velocity_truncations "$S1"/MOM_input "$S1"/MOM_parameter_doc.all \
       "$FDEST/stage1_ice_only/" 2>/dev/null || true
    cp "$S1"/INPUT/"$BED_FILENAME" "$FDEST"/ 2>/dev/null || true
    echo "[$(date)] task $SLURM_ARRAY_TASK_ID FAILED near line $1; evidence -> $FDEST" >&2
}
trap 'save_debug $LINENO' ERR

RSYNC_FLAGS=-a
rsync $RSYNC_FLAGS "$TEMPLATE_ICE"/ "$S1"/
[ -x "$S1/$EXE_NAME" ] || { echo "ERROR: no executable at $S1/$EXE_NAME" >&2; exit 1; }

# ==================== STAGE 1: ice-only spin-up ====================
cd "$S1"
MEMBER=$(python3 "$PREP_SCRIPT" \
            --csv "$PARAMS_CSV" --task-id "$SLURM_ARRAY_TASK_ID" \
            --rundir "$S1" --stage 1 \
            --set "DAYMAX=$STAGE1_DAYS" \
            --input-filename n \
            --bed-filename "$BED_FILENAME")

echo "[$(date)] member $MEMBER stage 1 (ice-only, ${STAGE1_DAYS}d) in $S1 on $(hostname)"
srun -n "$STAGE1_NTASKS" "$S1/$EXE_NAME"

ls "$S1"/RESTART/*.nc >/dev/null 2>&1 || {
    echo "ERROR: stage 1 wrote no restart files" >&2; exit 1; }

# ============ prepare the PERSISTENT stage-2 work directory ============
WORK=$WORKROOT/task_${SLURM_ARRAY_TASK_ID}
if [ -d "$WORK" ]; then
    echo "note: $WORK exists from a previous attempt; wiping it" >&2
    rm -rf "$WORK"
fi
mkdir -p "$WORK"
rsync $RSYNC_FLAGS "$TEMPLATE_CPL"/ "$WORK"/
[ -x "$WORK/$EXE_NAME" ] || { echo "ERROR: no executable at $WORK/$EXE_NAME" >&2; exit 1; }

# scrub state left over from the reference run: old restarts would falsely
# trigger 'restart found' in segment 1, and stale diag files would pollute
# the archive. (INPUT/ is kept -- it holds the grids/templates we need.)
rm -f "$WORK"/RESTART/*.nc "$WORK"/*.nc
mkdir -p "$WORK"/RESTART

# handoff: stage-1 final ice state in MISMIP_shelf_steady format
python3 "$INIT_SCRIPT" \
    --restart-dir "$S1/RESTART" \
    --template    "$WORK/INPUT/$STEADY_TEMPLATE" \
    --out         "$WORK/INPUT/$STEADY_FINAL"

# CSV params, bed generation + redirection, init-file redirection.
# DAYMAX/RESTINT here are placeholders: run_stage2.slurm rewrites them
# every segment, these --sets just guarantee the lines exist.
python3 "$PREP_SCRIPT" \
    --csv "$PARAMS_CSV" --task-id "$SLURM_ARRAY_TASK_ID" \
    --rundir "$WORK" --stage 2 \
    --set "DAYMAX=90" \
    --set "RESTINT=365" \
    --set "ICE_THICKNESS_FILE=\"$STEADY_FINAL\"" \
    --set "ICE_VELOCITY_FILE=\"$STEADY_FINAL\"" \
    --set "SURFACE_PRESSURE_FILE=\"$STEADY_FINAL\"" \
    --input-filename n \
    --bed-filename "$BED_FILENAME" > /dev/null

echo "$MEMBER" > "$WORK/MEMBER_ID"

# ==================== archive stage 1 ====================
DEST="$OUTROOT/member_$MEMBER"
mkdir -p "$DEST/stage1"
cp "$S1"/MOM_override "$S1"/bed_params.json          "$DEST/stage1/" 2>/dev/null || true
cp "$S1"/INPUT/"$BED_FILENAME"                       "$DEST/stage1/" 2>/dev/null || true
cp "$S1"/ice_shelf*.nc                               "$DEST/stage1/" 2>/dev/null || true
cp "$S1"/ice_shelf.stats "$S1"/logfile* "$S1"/warnfile* \
   "$S1"/*velocity_truncations                       "$DEST/stage1/" 2>/dev/null || true
cp "$WORK/INPUT/$STEADY_FINAL"                       "$DEST/stage1/" 2>/dev/null || true
cp "$WORK"/sponge_params.json                        "$DEST/stage1/" 2>/dev/null || true

echo "[$(date)] member $MEMBER stage 1 done; stage-2 workdir ready at $WORK"