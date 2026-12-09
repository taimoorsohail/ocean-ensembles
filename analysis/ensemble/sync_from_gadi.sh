#!/bin/bash
# Bring to Spartan what Gadi's archive job (experiments/gadi_jobs/archive.pbs) made for the IAF members run on
# Gadi, so the ensemble statistics include them. Called by storage_watcher.sh at the start of each pass.
#   * postprocessed/IAF_mNN/ (area and zonal means, annual and seasonal maps) -> Spartan postprocessed/
#   * the ensemble ledgers of Gadi (records seen and used)                    -> postprocessed/_ensemble/ledger/gadi/
#   * Gadi's running statistics per date (moved, not copied)                  -> postprocessed/_ensemble/incoming/gadi/,
#     which EnsembleToolkit.merge_incoming! then folds into pending/gadi/
#   * latitude_transports files and DONE markers                              -> outputs/IAF_mNN/
# Skipped while Gadi's archiver runs, so no file is fetched half-written. A member must not run on both machines:
# Gadi's postprocessed folder of a member replaces Spartan's.
set -u
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
PP=$ROOT/postprocessed
OUT=$ROOT/outputs
SC=/scratch/v46/txs156/ne-runs
G="ssh -o BatchMode=yes -o ConnectTimeout=30"
quiet() { grep -v "bashrc\|Loading\|singularity\|bind:"; }

$G gadi "test -d $SC/archive_logs/lock.d" 2>/dev/null && { echo "Gadi archiver running; sync skipped"; exit 0; }
$G gadi "test -d $SC/postprocessed" 2>/dev/null || { echo "nothing post-processed on Gadi yet"; exit 0; }

members=$($G gadi "cd $SC/postprocessed && ls -d IAF_m[0-9][0-9] 2>/dev/null" 2>/dev/null | quiet)
for m in $members; do
    rsync -a -e "$G" gadi:$SC/postprocessed/$m/ $PP/$m/ 2>&1 | quiet
done
mkdir -p $PP/_ensemble/ledger/gadi $PP/_ensemble/incoming/gadi
$G gadi "test -d $SC/postprocessed/_ensemble/ledger/gadi" 2>/dev/null && rsync -a -e "$G" gadi:$SC/postprocessed/_ensemble/ledger/gadi/ $PP/_ensemble/ledger/gadi/ 2>&1 | quiet
# (Gadi makes these folders the first time it post-processes a member file)
if $G gadi "test -d $SC/postprocessed/_ensemble/pending/gadi" 2>/dev/null; then
    rsync -a --remove-source-files --exclude='*.tmp' -e "$G" gadi:$SC/postprocessed/_ensemble/pending/gadi/ $PP/_ensemble/incoming/gadi/ 2>&1 | quiet
fi
for m in $($G gadi "cd $SC/outputs && ls -d IAF_m[0-9][0-9] 2>/dev/null" 2>/dev/null | quiet); do
    mkdir -p $OUT/$m
    rsync -a --include='latitude_transports*.jld2' --include='ocean_sections*.jld2' --include='DONE' --exclude='*' -e "$G" gadi:$SC/outputs/$m/ $OUT/$m/ 2>&1 | quiet
done
# Storm windows (outputs/IAF_logs/storm_windows.txt, added by add_storm_window.py when a run blows up): each
# machine gets the lines it is missing from the other, so a storm found on one protects the members on both.
# Lines are only ever appended, never rewritten, so a window added during the sync is not lost.
T=$OUT/IAF_logs/storm_windows.txt; touch $T
gadi_table=$($G gadi "cat $SC/outputs/IAF_logs/storm_windows.txt 2>/dev/null" 2>/dev/null | quiet | grep -v '^$')
[ -n "$gadi_table" ] && grep -vxF -f $T <<< "$gadi_table" >> $T
to_gadi=$(grep -vxF -f <(echo "$gadi_table") $T | grep -v '^$')
[ -n "$to_gadi" ] && $G gadi "cat >> $SC/outputs/IAF_logs/storm_windows.txt" <<< "$to_gadi" > /dev/null 2>&1
echo "synced from Gadi: ${members:-no members}"
