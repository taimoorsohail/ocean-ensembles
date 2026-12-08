#!/bin/bash
# Runs IAF members inside an interactive multi-GPU hold on Spartan, one member per GPU, instead of in the
# 4-hour job chain (iaf_member_job.sh). Start it in a tmux window of the hold:
#     bash hold_members.sh <hold job id> <member number> [<member number> ...]     e.g.  36059230 1 2 11 12
# Before starting, cancel any queued chain job of these members (squeue -u $USER -n IAF_m01 ...): two runs of
# the same member at once would write over each other's checkpoints.
#
# Each member runs in 24-hour segments: every segment restarts from the member's newest checkpoint, so a crash
# costs at most one segment. A member stops when it reaches the end of 2019 (DONE), when outputs/<member>/STOP
# or outputs/IAF_logs/STOP_ALL exists, or after three segments in a row without a new checkpoint.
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
        else
            echo $(( $(cat $out/failures 2>/dev/null || echo 0) + 1 )) > $out/failures
            log "run $RUN_ID ended (julia exit $status) WITHOUT a new checkpoint"
            sleep 60
        fi
    done
}

gpu=0
for n in "$@"; do
    m=$(printf 'IAF_m%02d' $n)
    squeue -h -u $USER -n $m -o %i | grep -q . && { echo "$m has a queued or running chain job; cancel it first"; exit 1; }
    run_member $n $gpu &
    gpu=$((gpu + 1))
    sleep 90   # stagger the starts so the members do not read the same files at the same moment
done
wait
echo "$(date) all members of hold $HOLD have stopped"
