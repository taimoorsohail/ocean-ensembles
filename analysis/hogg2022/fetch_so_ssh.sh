#!/bin/bash
# For one member: fetch each raw fields_5day file from Mediaflux by its exact path (listed in the storage
# watcher's manifest) and keep only the Southern Ocean parts: SSH (extract_so_ssh.jl -> outputs/_hogg_ssh/<member>/)
# and velocities at every saved depth (extract_so_vel.jl -> outputs/_hogg_vel/<member>/); then delete the raw file.
# Files still on Spartan's disk are read in place. Files with both extracts already are skipped.  (2026-12-14)
m=$1
ROOT=/data/gpfs/projects/punim2499/taimoor; G=$ROOT/gadi-ensembles
SSH=$G/outputs/_hogg_ssh/$m; VEL=$G/outputs/_hogg_vel/$m; TMP=$G/outputs/_restored/${HOGG_TMP:-hogg}/$m; mkdir -p $SSH $VEL $TMP
module load unimelb-mf-clients Julia/1.12.6 > /dev/null 2>&1
jl() { (cd $ROOT && julia --project=ocean-ensembles/experiments/submission_scripts gadi-ensembles/analysis/hogg2022/$1 "$2" "$3"); }
both() {   # both <raw file> <stem>
    # write to a .part file and rename only when finished, so a killed run never leaves a half-written extract
    [ -s $SSH/$2.jld2 ] || { jl extract_so_ssh.jl $1 $SSH/$2.jld2.part && mv $SSH/$2.jld2.part $SSH/$2.jld2; }
    [ -s $VEL/$2.jld2 ] || { jl extract_so_vel.jl $1 $VEL/$2.jld2.part && mv $VEL/$2.jld2.part $VEL/$2.jld2; }
}
for f in $(ls $G/outputs/$m/fields_5day_*.jld2 2>/dev/null); do both $f $(basename $f .jld2); done
awk -F'\t' -v m=$m '$2 == m && $3 ~ /^fields_5day/ {print $5 "/" $3}' $G/postprocessed/_pipeline/manifest.tsv | sort -u | while read p; do
    s=$(basename $p .jld2); [ -s $SSH/$s.jld2 ] && [ -s $VEL/$s.jld2 ] && continue
    unimelb-mf-download --csum-check --nb-workers 4 --quiet --out $TMP "$p" > /dev/null 2>&1
    if [ -s $TMP/$s.jld2 ]; then both $TMP/$s.jld2 $s; rm -f $TMP/$s.jld2
    else echo "$(date '+%F %T') $m: download failed for $p"; fi
done
echo "$(date '+%F %T') $m done: $(ls $SSH | wc -l) SSH files, $(ls $VEL | wc -l) velocity files"
