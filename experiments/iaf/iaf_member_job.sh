#!/bin/bash
#SBATCH -p gpu-h100,gpu-a100,gpu-a100-short
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs/IAF_logs/%x_%j.out
#
# One 4-hour job of one IAF ensemble member (MEMBER=IAF_mNN, passed with sbatch --export).
# 4-hour, 1-GPU jobs on either H100 or A100 (both 80 GB) start soonest on Spartan, whatever the fair share.
# The job queues its own successor as soon as it starts (afterany), so the next job waits in the queue
# while this one computes. The chain stops when:
#   * the member has reached the end of 2019 (outputs/<member>/DONE);
#   * outputs/<member>/STOP or outputs/IAF_logs/STOP_ALL exists (touch it to pause; delete it and
#     resubmit to carry on);
#   * three jobs in a row have ended without writing a new checkpoint (a crash loop); see the member's logs.
# A job that blows up (NaNs) adds a short-time-step window to outputs/IAF_logs/storm_windows.txt
# (add_storm_window.py), so the next job steps through that stretch at 15 minutes, then 7.5 minutes.
# Submit the first job of each member with setup_members.sh.
set -u
MEMBER=${MEMBER:?set MEMBER, e.g. sbatch --export=MEMBER=IAF_m01}
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
OUT=$ROOT/outputs/$MEMBER
LOGS=$ROOT/outputs/IAF_logs
F=${JRA55_IAF_DIR:-/data/gpfs/projects/punim2499/taimoor/forcing/JRA55-do-1-5-0}
SELF=$ROOT/experiments/iaf/iaf_member_job.sh
log() { echo "$(date '+%F %T') [$SLURM_JOB_ID $(hostname -s)] $*" | tee -a $OUT/chain.log; }

[ -e $OUT/DONE ] && { log "member finished; chain ends"; exit 0; }
[ -e $OUT/STOP ] || [ -e $LOGS/STOP_ALL ] && { log "STOP file found; chain ends"; exit 0; }

# Successor first, so it is queued for the whole time this job runs
next=$(sbatch --parsable --dependency=afterany:$SLURM_JOB_ID --job-name=$MEMBER --export=MEMBER=$MEMBER $SELF)
log "next job $next queued"

JOB_END=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s); export JOB_END
RUN_ID=$(( $(cat $OUT/last_run_id 2>/dev/null || echo 0) + 1 )); echo $RUN_ID > $OUT/last_run_id; export RUN_ID MEMBER

# Room on the project disk: wait up to 30 minutes, else end this job (the next one, already queued, tries again)
source $ROOT/experiments/iaf/disk_guard.sh
for i in $(seq 1 6); do disk_ok && break; [ $i = 1 ] && log "only $(free_gb) GB free on the project disk; waiting until $DISK_RESUME_GB GB are free"; sleep 300; done
disk_ok || { log "still only $(free_gb) GB free; this job ends (the next one tries again)"; exit 0; }

# The forcing for this year and the next must be on disk (the forcing manager copies it from Gadi)
year=$( [ -s $OUT/model_date.txt ] && cut -c1-4 $OUT/model_date.txt || echo 1958 )
ready() {
    local y n
    for y in $year $((year + 1)); do
        [ $y -gt 2019 ] && continue
        n=$(find $F -maxdepth 1 -name "*_gr_${y}*.nc" -size +1M | wc -l)
        [ $n -lt 11 ] && return 1
    done
    return 0
}
for i in $(seq 1 60); do ready && break; [ $i = 1 ] && log "waiting for the $year-$((year + 1)) forcing"; sleep 30; done
ready || { log "forcing for $year-$((year + 1)) not on disk after 30 minutes; this job ends (the next one tries again)"; exit 1; }

newest_checkpoint() { ls -t $OUT/IAF_sxtdeg_checkpoint_iteration*.jld2 2>/dev/null | head -1; }
before=$(newest_checkpoint)
log "run $RUN_ID starting on $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1) from ${before:-the seed} (model date $(cat $OUT/model_date.txt 2>/dev/null || echo 'not started'))"

module load Julia/1.12.6
cd $ROOT/experiments/submission_scripts
# Julia's output goes through a pipe: written straight to a file it is held back and the log stays empty
julia --project $ROOT/experiments/IAF_sxtdeg_member.jl 2>&1 | cat > $OUT/${MEMBER}_run$(printf %04d $RUN_ID).log
status=${PIPESTATUS[0]}

after=$(newest_checkpoint)
if [ -n "$after" ] && [ "$after" != "$before" ]; then
    echo 0 > $OUT/failures
    log "run $RUN_ID ended (julia exit $status); model date $(cat $OUT/model_date.txt 2>/dev/null); checkpoint $(basename $after)"
elif ! disk_ok; then
    log "run $RUN_ID ended (julia exit $status) WITHOUT a new checkpoint, with only $(free_gb) GB free on the disk; not counted as a failure"
else
    fails=$(( $(cat $OUT/failures 2>/dev/null || echo 0) + 1 )); echo $fails > $OUT/failures
    log "run $RUN_ID ended (julia exit $status) WITHOUT a new checkpoint ($fails in a row)"
    # A blow-up (NaNs) gets a short-time-step window in the shared storm table, so the next job steps through it
    python3 $ROOT/experiments/iaf/add_storm_window.py $OUT/${MEMBER}_run$(printf %04d $RUN_ID).log $LOGS/storm_windows.txt 2>&1 | while read -r line; do log "$line"; done
    if [ $fails -ge 3 ]; then scancel $next; log "three failed runs in a row: chain stopped (see ${MEMBER}_run*.log)"; fi
fi
[ -e $OUT/DONE ] && { scancel $next; log "member reached the end of 2019"; }
exit $status
