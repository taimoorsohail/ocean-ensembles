#!/bin/bash
#SBATCH -p sapphire
#SBATCH --time=7-00:00:00
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --job-name=jra55-forcing
#SBATCH --output=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs/IAF_logs/forcing_manager_%j.out
#
# Keeps a rolling window of JRA55-do v1.5.0 forcing (one file per variable per year, ~12.6 GB a year) on
# Spartan for the IAF ensemble, copied from Gadi (/g/data/qv56). All 62 years would be ~785 GB, too much to
# keep next to 20 members' checkpoints, so only the years the members need are kept:
#   * the river and iceberg files (land, landIce; 4 GB in all) for every year, always;
#   * the atmosphere files for 1958 (NumericalEarth reads the grid from the first year's file), always;
#   * the atmosphere files from one year before the slowest member to AHEAD years after the fastest one.
# Every other year is left as an EMPTY placeholder file. NumericalEarth only downloads files that do not
# exist, and only opens the files of the years it is simulating, so the placeholders stop it from trying
# to download all 62 years when a member starts. A member reaching a placeholder year would fail loudly.
# Each member's year comes from outputs/IAF_mNN/model_date.txt, which the run rewrites every model day.
# Copies are atomic (rsync writes a temporary file, then renames it).
# Touch $F/STOP to end the loop. The job resubmits itself shortly before its time limit.
set -u
F=/data/gpfs/projects/punim2499/taimoor/forcing/JRA55-do-1-5-0
OUT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs
SRC=/g/data/qv56/replicas/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-5-0
GADI="txs156@gadi-dm.nci.org.au"
RSH="ssh -o BatchMode=yes -o ServerAliveInterval=60 -i $HOME/.ssh/id_ed25519_hpc2"   # for rsync
SSH="$RSH -n"                                                                             # for commands
AHEAD=${AHEAD:-2}
PASS_MINUTES=${PASS_MINUTES:-10}
ATMOS="atmos/3hrPt/tas atmos/3hrPt/huss atmos/3hrPt/psl atmos/3hrPt/uas atmos/3hrPt/vas atmos/3hr/rlds atmos/3hr/rsds atmos/3hr/prra atmos/3hr/prsn"
LAND="land/day/friver landIce/day/licalvf"
LOG=$F/manager.log
log() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
start=$(date +%s)
# One manager at a time (mkdir is atomic). A lock whose owner has ended is stale.
if ! mkdir $F/lock.d 2>/dev/null; then
    owner=$(cat $F/lock.d/owner 2>/dev/null)
    if [[ "$owner" =~ ^[0-9]+$ ]] && squeue -h -j "$owner" 2>/dev/null | grep -q .; then echo "manager $owner is running"; exit 0; fi
    rm -rf $F/lock.d; mkdir $F/lock.d || exit 0
fi
echo "${SLURM_JOB_ID:-$$}" > $F/lock.d/owner
trap 'rm -rf $F/lock.d' EXIT

# Manifest of every source file and its size (made once)
if [ ! -s $F/manifest.txt ]; then
    $SSH $GADI "for v in $ATMOS $LAND; do d=\$(ls -d $SRC/\$v/gr/v* | tail -1); find \$d -name '*.nc' -printf \"\$v %f %s\n\"; done" > $F/manifest.tmp \
        && mv $F/manifest.tmp $F/manifest.txt || { log "could not list the source files on Gadi"; exit 1; }
    log "manifest: $(wc -l < $F/manifest.txt) files"
fi

year_of() { grep -oE '_gr_[0-9]{4}' <<< "$1" | cut -c5-; }

fetch() {   # fetch <var path> <file name>
    local d; d=$($SSH $GADI "ls -d $SRC/$1/gr/v* | tail -1")
    rsync -a -e "$RSH" "$GADI:$d/$2" "$F/" < /dev/null || { log "copy of $2 failed"; return 1; }
}

one_pass() {
    # Years the members are in now
    local years=() y min max
    for f in $OUT/IAF_m*/model_date.txt; do [ -s "$f" ] && years+=($(cut -c1-4 "$f")); done
    if [ ${#years[@]} -eq 0 ]; then min=1958; max=1958
    else min=$(printf '%s\n' "${years[@]}" | sort -n | head -1); max=$(printf '%s\n' "${years[@]}" | sort -n | tail -1); fi
    local lo=$((min - 1)) hi=$((max + AHEAD)) copied=0 dropped=0
    while read -r var name size <&3; do
        y=$(year_of "$name"); local path=$F/$name
        local want=0
        [[ $var == land* ]] && want=1
        [ "$y" -eq 1958 ] && want=1
        [ "$y" -ge $lo ] && [ "$y" -le $hi ] && want=1
        if [ $want = 1 ]; then
            if [ "$(stat -c %s "$path" 2>/dev/null)" != "$size" ]; then fetch "$var" "$name" && copied=$((copied + 1)); fi
        else
            if [ ! -e "$path" ]; then : > "$path"
            elif [ "$(stat -c %s "$path")" != 0 ]; then rm -f "$path" && : > "$path" && dropped=$((dropped + 1)); fi
        fi
    done 3< $F/manifest.txt
    log "members in $min..$max (${#years[@]} reporting); keeping $lo..$hi; copied $copied, dropped $dropped; forcing on disk $(du -sh $F | cut -f1)"
}

[ "${ONCE:-0}" = 1 ] && { one_pass; exit 0; }   # ONCE=1 bash jra55_forcing_manager.sh: a single pass
while [ ! -e $F/STOP ]; do
    one_pass
    # Resubmit an hour before the 7-day limit (a short overlap of two managers is harmless)
    if [ $(( $(date +%s) - start )) -gt $(( 7*86400 - 3600 )) ] && [ -n "${SLURM_JOB_ID:-}" ]; then
        sbatch /data/gpfs/projects/punim2499/taimoor/gadi-ensembles/experiments/iaf/jra55_forcing_manager.sh > /dev/null && log "resubmitted"; exit 0
    fi
    sleep $(( PASS_MINUTES * 60 ))
done
log "STOP file found; manager ending"
