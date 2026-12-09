#!/bin/bash
# Make the compact surface files (ryf_extract_surface.jl) for model years FIRST..LAST of the RYF control (default
# 78..87, the last ten complete years in Dec 2026). For each year: raw fields_5day files still on disk are used as
# they are; the others are downloaded from Mediaflux at their exact paths (from the storage watcher's manifest,
# never a search) into outputs/_restored/RYF_control_tmp/, used, and deleted again.
# Run on a compute node: bash ryf_extract_years.sh [FIRST LAST]
set -u
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
FIRST=${1:-78}; LAST=${2:-87}
MANIFEST=$ROOT/postprocessed/_pipeline/manifest.tsv
TMP=$ROOT/outputs/_restored/RYF_control_tmp; mkdir -p $TMP
LOG=$ROOT/postprocessed/RYF_control/surface5day/extract.log; mkdir -p $(dirname $LOG)
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
module load Julia/1.12.6 > /dev/null 2>&1
cd $ROOT/experiments/submission_scripts

for year in $(seq $FIRST $LAST); do
    files=()
    names=$(awk -F'\t' -v p="_part${year}.jld2" '$2=="RYF_control" && $3 ~ /^fields_5day/ && index($3, p) {print $3"\t"$5}' $MANIFEST | sort -u)
    for d in $ROOT/outputs/RYF_control $ROOT/outputs/_restored/RYF_control; do
        for f in $d/fields_5day_sxtdeg_RYF_run*_part${year}.jld2; do [ -e "$f" ] && files+=("$f"); done
    done
    downloaded=()
    while IFS=$'\t' read -r name mfdir; do
        [ -z "$name" ] && continue
        printf '%s\n' "${files[@]}" | grep -q "/$name$" && continue
        log "year $year: downloading $name"
        /apps/unimelb-mf-clients/current/bin/unimelb-mf-download --quiet --nb-workers 4 --csum-check --out $TMP "$mfdir/$name" >> $LOG 2>&1
        if [ -s $TMP/$name ]; then files+=("$TMP/$name"); downloaded+=("$TMP/$name"); else log "year $year: download of $name FAILED"; fi
    done <<< "$names"
    [ ${#files[@]} -eq 0 ] && { log "year $year: no raw files found"; continue; }
    log "year $year: extracting from $(for f in "${files[@]}"; do basename $f; done | tr '\n' ' ')"
    julia --project ../../analysis/ryf_extract_surface.jl $year "${files[@]}" >> $LOG 2>&1 || log "year $year: extraction FAILED"
    for f in "${downloaded[@]}"; do rm -f "$f"; done
done
# Monthly sea-ice files of the same years (small, kept) for the sea-ice maps and animation
ICE=$ROOT/outputs/_restored/RYF_control_seaice; mkdir -p $ICE
for year in $(seq $FIRST $LAST); do
    awk -F'\t' -v p="_part${year}.jld2" '$2=="RYF_control" && $3 ~ /^sea_ice_monthly/ && index($3, p) {print $3"\t"$5}' $MANIFEST | sort -u |
    while IFS=$'\t' read -r name mfdir; do
        [ -e $ICE/$name ] || [ -e $ROOT/outputs/RYF_control/$name ] && continue
        /apps/unimelb-mf-clients/current/bin/unimelb-mf-download --quiet --csum-check --out $ICE "$mfdir/$name" >> $LOG 2>&1 \
            && log "sea ice: $name" || log "sea ice: download of $name FAILED"
    done
done
log "years $FIRST-$LAST done"
