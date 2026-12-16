#!/bin/bash
# Runs inside an analysis job: delete unreadable extracts, then fetch + extract the four members in parallel,
# then a second pass to fill anything a failed download skipped.  (2026-12-14)
ROOT=/data/gpfs/projects/punim2499/taimoor; S=$ROOT/claude-notes/scripts
module load Julia/1.12.6 > /dev/null 2>&1
(cd $ROOT && julia --project=ocean-ensembles/experiments/submission_scripts $S/check_extracts.jl)
for pass in 1 2; do
    for m in IAF_m01 IAF_m02 IAF_m11 IAF_m12; do bash $S/fetch_so_ssh.sh $m >> $ROOT/claude-notes/fetch_so_ssh_$m.log 2>&1 & done
    wait
done
echo "$(date '+%F %T') extraction finished"
