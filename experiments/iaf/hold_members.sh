#!/bin/bash
# Runs IAF members inside an interactive multi-GPU hold on Spartan, one member per GPU, instead of in the
# 4-hour job chain (iaf_member_job.sh). Start it in a tmux window of the hold:
#     bash hold_members.sh <hold job id> <member number> [<member number> ...]     e.g.  36059230 1 2 11 12
# Before starting, cancel any queued chain job of these members (squeue -u $USER -n IAF_m01 ...): two runs of
# the same member at once would write over each other's checkpoints.
#
# Each member runs in 24-hour segments: every segment restarts from the member's newest checkpoint, so a crash
# costs at most one segment. A member stops when it reaches the end of 2019 (DONE), when outputs/<member>/STOP
# or outputs/IAF_logs/STOP_ALL exists, or after three segments in a row without a new checkpoint. A segment that
# blows up (NaNs) adds a short-time-step window to outputs/IAF_logs/storm_windows.txt (add_storm_window.py), so
# the next try steps through that stretch at 15 minutes, then 7.5 minutes.
# About 1 hour before the hold ends, each unfinished member is handed back to the 4-hour job chain
# (setup_members.sh submits its next job), so it keeps going after the hold.
# Log of each member: outputs/<member>/chain.log, as for the job chain.
set -u
HOLD=${1:?hold job id}; shift
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
LOGS=$ROOT/outputs/IAF_logs
F=${JRA55_IAF_DIR:-/data/gpfs/projects/punim2499/taimoor/forcing/JRA55-do-1-5-0}
HOLD_END=$(date -d "$(squeue -h -j $HOLD -o %e)" +%s)
SEGMENT=$((24 * 3600))
HANDOVER=3600    # seconds before the hold ends when members go back to the job chain
module load Julia/1.12.6
source $ROOT/experiments/iaf/disk_guard.sh

run_member() {   # run_member <member number> <gpu index>
    local m=$(printf 'IAF_m%02d' $1) gpu=$2
    local out=$ROOT/outputs/$m
    log() { echo "$(date '+%F %T') [hold $HOLD $(hostname -s) GPU $gpu] $*" | tee -a $out/chain.log; }
    newest_checkpoint() { ls -t $out/IAF_sxtdeg_checkpoint_iteration*.jld2 2>/dev/null | head -1; }
    while true; do
        [ -e $out/DONE ] && { log "member finished"; return; }
        [ -e $out/STOP ] || [ -e $LOGS/STOP_ALL ] && { log "STOP file found; member stops"; return; }
        [ "$(cat $out/failures 2>/dev/null || echo 0)" -ge 3 ] && { log "three failed segments in a row; member stops"; return; }
        local now=$(date +%s)
        if [ $((HOLD_END - now)) -lt $((HANDOVER + 1800)) ]; then
            log "hold ends soon; handing the member back to the 4-hour job chain"
            bash $ROOT/experiments/iaf/setup_members.sh $1 | tee -a $out/chain.log
            return
        fi
        # Wait for room on the project disk (the storage watcher moves closed outputs to Mediaflux)
        if ! disk_ok; then
            log "only $(free_gb) GB free on the project disk; waiting until $DISK_RESUME_GB GB are free"
            while ! disk_ok && [ $(( HOLD_END - $(date +%s) )) -ge $((HANDOVER + 1800)) ]; do sleep 600; done
            continue
        fi
        export JOB_END=$(( now + SEGMENT < HOLD_END - HANDOVER ? now + SEGMENT : HOLD_END - HANDOVER ))
        export RUN_ID=$(( $(cat $out/last_run_id 2>/dev/null || echo 0) + 1 )); echo $RUN_ID > $out/last_run_id
        export MEMBER=$m CUDA_VISIBLE_DEVICES=$gpu
        # The forcing for this year and the next must be on disk (the forcing manager copies it from Gadi)
        local year=$( [ -s $out/model_date.txt ] && cut -c1-4 $out/model_date.txt || echo 1958 ) y i ok
        for i in $(seq 1 60); do
            ok=1
            for y in $year $((year + 1)); do
                [ $y -gt 2019 ] && continue
                [ $(find $F -maxdepth 1 -name "*_gr_${y}*.nc" -size +1M | wc -l) -lt 11 ] && ok=0
            done
            [ $ok = 1 ] && break
            [ $i = 1 ] && log "waiting for the $year-$((year + 1)) forcing"
            sleep 30
        done
        local before=$(newest_checkpoint)
        log "run $RUN_ID starting on $(nvidia-smi -i $gpu --query-gpu=name --format=csv,noheader) from ${before:-the seed} (model date $(cat $out/model_date.txt 2>/dev/null || echo 'not started')), until $(date -d @$JOB_END '+%F %T')"
        # Julia's output goes through a pipe: written straight to a file it is held back and the log stays empty
        (cd $ROOT/experiments/submission_scripts || exit 1
         julia --project $ROOT/experiments/IAF_sxtdeg_member.jl 2>&1 | cat > $out/${m}_run$(printf %04d $RUN_ID).log
         exit ${PIPESTATUS[0]})
        local status=$? after=$(newest_checkpoint)
        if [ -n "$after" ] && [ "$after" != "$before" ]; then
            echo 0 > $out/failures
            log "run $RUN_ID ended (julia exit $status); model date $(cat $out/model_date.txt 2>/dev/null); checkpoint $(basename $after)"
        elif ! disk_ok; then
            log "run $RUN_ID ended (julia exit $status) WITHOUT a new checkpoint, with only $(free_gb) GB free on the disk; not counted as a failure"
        else
            echo $(( $(cat $out/failures 2>/dev/null || echo 0) + 1 )) > $out/failures
            log "run $RUN_ID ended (julia exit $status) WITHOUT a new checkpoint"
            # A blow-up (NaNs) gets a short-time-step window in the shared storm table, so the next try steps through it
            python3 $ROOT/experiments/iaf/add_storm_window.py $out/${m}_run$(printf %04d $RUN_ID).log $LOGS/storm_windows.txt 2>&1 | while read -r line; do log "$line"; done
            sleep 60
        fi
    done
}

# Keep the 7-day queue full: when an IAF_hold job starts, it submits the next one at once, so one hold is always
# waiting and building up priority (Spartan lets only 1 pending 7-day job per user do that, and runs at most 2).
# mkdir succeeds only once, so only one of the job's nodes submits.
if [[ "$(squeue -h -j $HOLD -o %j)" == IAF_hold* ]] && mkdir $LOGS/successor_of_$HOLD 2>/dev/null; then
    if ls -d $ROOT/outputs/IAF_m* | while read d; do [ -e $d/DONE ] || echo $d; done | grep -q .; then   # members left to run
        id=$(sbatch --parsable -J IAF_hold_auto --export=PLAN=auto $ROOT/experiments/iaf/iaf_hold_job.sh)
        echo "$(date '+%F %T') hold $HOLD started; submitted the next 7-day hold $id" | tee -a $LOGS/hold_queue.log
    fi
fi

# Members given on the command line: a pending chain job is cancelled; one whose chain job is running is skipped
members=()
for n in "$@"; do
    m=$(printf 'IAF_m%02d' $n)
    if squeue -h -u $USER -n $m -t RUNNING,CONFIGURING,COMPLETING -o %i | grep -q .; then
        echo "$m is running in the 4-hour chain; skipped"; continue
    fi
    for j in $(squeue -h -u $USER -n $m -t PENDING -o %i); do scancel $j && echo "$m: cancelled pending chain job $j"; done
    members+=($n)
done
# Fill every GPU: members that are free (free_members.sh) are claimed, the least advanced first. The lock stops
# the two nodes of a hold (or two holds) from claiming the same member; the claim line in chain.log marks it busy.
ngpus=$(nvidia-smi -L | wc -l)
if [ ${#members[@]} -lt $ngpus ]; then
    exec 9>$LOGS/claim.lock; flock 9
    for n in $(bash $ROOT/experiments/iaf/free_members.sh); do
        [ ${#members[@]} -ge $ngpus ] && break
        [[ " ${members[*]} " == *" $n "* ]] && continue
        m=$(printf 'IAF_m%02d' $n)
        for j in $(squeue -h -u $USER -n $m -t PENDING -o %i); do scancel $j && echo "$m: cancelled pending chain job $j"; done
        echo "$(date '+%F %T') [hold $HOLD $(hostname -s)] member claimed by this hold" | tee -a $ROOT/outputs/$m/chain.log
        members+=($n)
    done
    flock -u 9; exec 9>&-
fi
echo "$(date) hold $HOLD on $(hostname -s): $ngpus GPUs, members ${members[*]:-none}"

gpu=0
for n in "${members[@]}"; do
    run_member $n $gpu &
    gpu=$((gpu + 1))
    sleep 90   # stagger the starts so the members do not read the same files at the same moment
done
wait
echo "$(date) all members of hold $HOLD have stopped"
