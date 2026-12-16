#!/bin/bash
# RYF control, model-year parts 78–87: Southern Ocean u, v, T at every saved depth (same extraction as the IAF members,
# extract_so_vel.jl) into outputs/_hogg_vel/RYF_control/, for the depth climatology and drift of the agreed eddy method.
# Raw files are downloaded at their exact Mediaflux paths from the manifest (never a search), used, then deleted.
set -u
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
MANIFEST=$ROOT/postprocessed/_pipeline/manifest.tsv
TMP=$ROOT/outputs/_restored/RYF_vel_tmp; OUT=$ROOT/outputs/_hogg_vel/RYF_control; mkdir -p $TMP $OUT
log() { echo "$(date '+%F %T') $*"; }
module load Julia/1.12.6 > /dev/null 2>&1
cd /data/gpfs/projects/punim2499/taimoor
awk -F'\t' '$2=="RYF_control" && $3 ~ /^fields_5day/ && ($3 ~ /_part(7[89]|8[0-7])\.jld2$/) {print $3"\t"$5}' $MANIFEST | sort -u |
while IFS=$'\t' read -r name mfdir; do
    [ -s $OUT/$name ] && { log "$name already extracted"; continue; }
    log "downloading $name"
    /apps/unimelb-mf-clients/current/bin/unimelb-mf-download --quiet --nb-workers 4 --csum-check --out $TMP "$mfdir/$name" || { log "download of $name FAILED"; continue; }
    log "extracting $name"
    julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/extract_so_vel.jl $TMP/$name $OUT/$name.part && mv $OUT/$name.part $OUT/$name || log "extraction of $name FAILED"
    rm -f $TMP/$name
done
log "done"
