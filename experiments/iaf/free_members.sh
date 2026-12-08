#!/bin/bash
# Prints the numbers of the Spartan IAF members that a 7-day hold may take over right now, the least advanced
# (earliest model date) first, so members that have fallen behind catch up.
# A member is left out when it:
#   * is finished (DONE), stopped (STOP, or IAF_logs/STOP_ALL) or has failed three segments in a row;
#   * runs on Gadi (listed in outputs/IAF_logs/gadi_members.txt);
#   * has a 4-hour chain job that is running (a pending chain job does not count: the hold cancels it);
#   * is running in another hold that is still going (the last line of its chain.log names that hold).
set -u
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
LOGS=$ROOT/outputs/IAF_logs
[ -e $LOGS/STOP_ALL ] && exit 0
gadi=" $(cat $LOGS/gadi_members.txt 2>/dev/null | tr '\n' ' ') "
for n in $(seq 1 20); do
    m=$(printf 'IAF_m%02d' $n); out=$ROOT/outputs/$m
    [ -d $out ] || continue
    [[ "$gadi" == *" $n "* ]] && continue
    { [ -e $out/DONE ] || [ -e $out/STOP ]; } && continue
    [ "$(cat $out/failures 2>/dev/null || echo 0)" -ge 3 ] && continue
    squeue -h -u $USER -n $m -t RUNNING,CONFIGURING,COMPLETING -o %i | grep -q . && continue
    last=$(tail -1 $out/chain.log 2>/dev/null)
    hold=$(echo "$last" | grep -o '\[hold [0-9]*' | grep -o '[0-9]*')
    if [ -n "$hold" ] && ! echo "$last" | grep -q "handing the member back\|member stops\|member finished\|STOP file"; then
        squeue -h -j $hold -t RUNNING -o %i 2>/dev/null | grep -q . && continue
    fi
    echo "$(cat $out/model_date.txt 2>/dev/null || echo 0000) $n"
done | sort | awk '{print $2}'
