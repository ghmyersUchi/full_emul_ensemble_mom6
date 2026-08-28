#!/bin/bash
#SBATCH --job-name=mom6_stage2
#SBATCH --clusters=c5
#SBATCH -n 80
#SBATCH --qos=normal
#SBATCH --partition=batch
#SBATCH --time=16:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --open-mode=append
#SBATCH --requeue
#SBATCH --account=gfdl_o
#
# STAGE 2 of the 2-stage ensemble: coupled ice-ocean run in the persistent
# GPFS work directory that run_stage1.slurm prepared. Uses the standard
# GFDL segmented-run pattern to exceed the wall-clock limit:
#
#   segment 1 : no files in RESTART/  -> input_filename='n', initialize from
#               the stage-1 handoff in INPUT/ (restart_input_dir is ignored
#               under 'n')
#   segment N : RESTART/*.nc present  -> input_filename='r',
#               restart_input_dir='RESTART/', model clock continues
#   timeout   : MOM6 is killed at SEGMENT_TIMEOUT, and if restarts exist the
#               job requeues ITSELF; the segment loop continues until the
#               model reaches STAGE2_TOTAL_DAYS, then results are archived.
#
# To EXTEND a finished run later: raise STAGE2_TOTAL_DAYS and resubmit --
# the restart detection picks up where it left off.
#
# submit (after stage 1, with matching array):
#   sbatch -M c5 --array=0-49 --dependency=aftercorr:<stage1_jobid> run_stage2.slurm

set -euo pipefail

export KMP_STACKSIZE=512m
export NC_BLKSZ=1M
export F_UFMTENDIAN=big
export FI_VERBS_PREFER_XRC=0

ENSROOT=/gpfs/f5/gfdl_o/scratch/Gabriel.Myers/full_ensemble
OUTROOT=$ENSROOT/output
WORKROOT=$ENSROOT/work
EXE_NAME=MOM6

STAGE2_TOTAL_DAYS=3650       # ABSOLUTE model end time [days] across all segments
STAGE2_RESTINT=365            # restart write interval [days], MUST MATCH THE diag_table new_file_freq 
SEGMENT_TIMEOUT=15.6h        # leave ~30 min of the 16 h limit for requeue logic

WORK=$WORKROOT/task_${SLURM_ARRAY_TASK_ID}
[ -d "$WORK" ] || { echo "ERROR: $WORK not found -- run stage 1 first" >&2; exit 1; }
MEMBER=$(cat "$WORK/MEMBER_ID")
cd "$WORK"

# ---- run-length knobs: rewritten every segment (idempotent) ----
sed -i -E "s|^(#override[[:space:]]+DAYMAX[[:space:]]*=[[:space:]]*).*|\1${STAGE2_TOTAL_DAYS}|"  MOM_override
sed -i -E "s|^(#override[[:space:]]+RESTINT[[:space:]]*=[[:space:]]*).*|\1${STAGE2_RESTINT}|"    MOM_override

# ---- restart detection: the filesystem is the state machine ----
if ls RESTART/*.nc >/dev/null 2>&1; then
    echo "[$(date)] member $MEMBER: RESTART files found -> continuing ('r')"
    sed -i -E "s|(input_filename[[:space:]]*=[[:space:]]*)'[nrNRF]'|\1'r'|"          input.nml
    sed -i -E "s|(restart_input_dir[[:space:]]*=[[:space:]]*)'[^']*'|\1'RESTART/'|"  input.nml
else
    echo "[$(date)] member $MEMBER: no restarts -> fresh start ('n') from stage-1 handoff"
    sed -i -E "s|(input_filename[[:space:]]*=[[:space:]]*)'[nrNRF]'|\1'n'|"          input.nml
    sed -i -E "s|(restart_input_dir[[:space:]]*=[[:space:]]*)'[^']*'|\1'INPUT/'|"    input.nml
fi

echo "[$(date)] member $MEMBER stage-2 segment starting in $WORK on $(hostname)"
rc=0
timeout "$SEGMENT_TIMEOUT" srun -n "$SLURM_NTASKS" "./$EXE_NAME" || rc=$?

if [ "$rc" -eq 124 ]; then
    echo "[$(date)] member $MEMBER: segment hit $SEGMENT_TIMEOUT timeout"
    if ls RESTART/*.nc >/dev/null 2>&1; then
        JOBREF=${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}
        JOBREF=${JOBREF:-$SLURM_JOB_ID}
        echo "  restarts present -> requeueing $JOBREF for the next segment"
        scontrol -M c5 requeue "$JOBREF"
        exit 0
    else
        echo "FATAL: timed out with NO restart files -- lower STAGE2_RESTINT" >&2
        exit 1
    fi
elif [ "$rc" -ne 0 ]; then
    echo "FATAL: member $MEMBER MOM6 exited rc=$rc; evidence is in $WORK" >&2
    exit "$rc"
fi

# ---- rc=0: model reached STAGE2_TOTAL_DAYS -> archive ----
DEST="$OUTROOT/member_$MEMBER"
mkdir -p "$DEST/stage2"
cp "$WORK"/*.nc          "$DEST/stage2/" 2>/dev/null || echo "note: no .nc output for member $MEMBER stage 2" >&2
cp "$WORK"/*.stats       "$DEST/stage2/" 2>/dev/null || echo "note: no .stats output for member $MEMBER stage 2" >&2
cp "$WORK"/input.nml     "$DEST/stage2/" 2>/dev/null || echo "note: no input.nml for member $MEMBER stage 2" >&2
cp "$WORK"/MOM_input     "$DEST/stage2/" 2>/dev/null || echo "note: MOM_input copy failed for member $MEMBER" >&2
cp "$WORK"/MOM_override  "$DEST/stage2/" 2>/dev/null || echo "note: MOM_override copy failed for member $MEMBER" >&2
cp "$WORK"/*velocity_truncations "$WORK"/logfile* "$WORK"/warnfile* "$DEST/stage2/" 2>/dev/null || true

# ---- clean up the work directory (successful completion only) ----
# Only reachable when MOM6 exited rc=0, i.e. the model reached
# STAGE2_TOTAL_DAYS. Failed and timed-out members return earlier, so their
# work directories stay fully intact for inspection.
CLEANUP_WORKDIR=true          # false -> keep everything in $WORK


if [ "$CLEANUP_WORKDIR" = true ]; then
    if ls "$DEST/stage2"/*.nc >/dev/null 2>&1; then
        # Remove only what is now duplicated in $DEST/stage2.
        # RESTART/ and INPUT/ are deliberately KEPT: they are what lets you
        # extend this member later (raise STAGE2_TOTAL_DAYS and resubmit
        # run_stage2.slurm) without repeating the stage-1 spin-up.
        rm -f "$WORK"/*.nc "$WORK"/*.stats
        echo "[$(date)] member $MEMBER: removed duplicated output from $WORK"
    else
        echo "WARNING: no .nc files in $DEST/stage2 -- NOT cleaning $WORK" >&2
    fi
fi

echo "[$(date)] member $MEMBER stage 2 COMPLETE (${STAGE2_TOTAL_DAYS} days) -> $DEST/stage2"
