#!/bin/bash
# Makes the 20 IAF member folders (outputs/IAF_m01 ... IAF_m20) and submits each member's first job.
#   m01-m10: seeds of 17-26 March, model year 89  ->  start 17-26 March 1958
#   m11-m20: seeds of 19-28 September, year 89    ->  start 19-28 September 1958
# The control's model year is 365 days and 1958 is not a leap year, so day N of the seed's year is day N of 1958.
# Usage: setup_members.sh [member numbers...]   (default: all 20). A member that already has a seed.txt
# is not changed; its job is only submitted if none is queued or running.
set -u
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
SEEDS=$ROOT/outputs/RYF_control/ensemble_seeds
mkdir -p $ROOT/outputs/IAF_logs
mapfile -t seed_files < <(ls $SEEDS/RYF_control_seed_y089_*.jld2)   # alphabetical = by date (MMDD in the name)
[ ${#seed_files[@]} -eq 20 ] || { echo "expected 20 seeds, found ${#seed_files[@]}"; exit 1; }
members=("$@"); [ ${#members[@]} -eq 0 ] && members=($(seq 1 20))
for n in "${members[@]}"; do
    m=$(printf 'IAF_m%02d' $n); dir=$ROOT/outputs/$m; seed=${seed_files[$((n - 1))]}
    mkdir -p $dir
    if [ ! -s $dir/seed.txt ]; then
        model_day=$(basename $seed | grep -oE '_day[0-9]+' | grep -oE '[0-9]+')
        printf '%s\n%d\n' "$seed" $((model_day - 89 * 365)) > $dir/seed.txt
    fi
    start=$(date -d "1958-01-01 + $(sed -n 2p $dir/seed.txt) days" +%F)
    if squeue -h -u $USER -n $m | grep -q .; then echo "$m: a job is already queued or running"; continue; fi
    id=$(sbatch --parsable --job-name=$m --export=MEMBER=$m $ROOT/experiments/iaf/iaf_member_job.sh)
    echo "$m: seed $(basename $seed) -> starts $start; job $id"
done
