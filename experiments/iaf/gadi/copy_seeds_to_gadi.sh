#!/bin/bash
#SBATCH -p sapphire
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH -J iaf_seeds_to_gadi
#SBATCH -o /data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs/IAF_logs/%x_%j.out
# Copies the seed checkpoints of the IAF members that run on Gadi (default m15-m20) from Spartan to
# Gadi's /scratch, and writes each member's seed.txt on Gadi with the Gadi path of its seed.
# Usage: sbatch copy_seeds_to_gadi.sh [member numbers, e.g. "15 16 17 18 19 20"]
set -u
MEMBERS=${1:-"15 16 17 18 19 20"}
GADI="txs156@gadi-dm.nci.org.au"
RSH="ssh -o BatchMode=yes -o ServerAliveInterval=60 -i $HOME/.ssh/id_ed25519_hpc2"
SSH="$RSH -n"
LOCAL=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs
REMOTE=/scratch/v46/txs156/ne-runs/outputs

$SSH $GADI "mkdir -p $REMOTE/RYF_control/ensemble_seeds"
for n in $MEMBERS; do
    m=IAF_m$n
    seed=$(head -1 $LOCAL/$m/seed.txt); start_day=$(sed -n 2p $LOCAL/$m/seed.txt)
    echo "$(date) $m: copying $(basename $seed)"
    # --partial lets a broken copy resume; the checksum check below catches a damaged file
    rsync -a --partial -e "$RSH" "$seed" $GADI:$REMOTE/RYF_control/ensemble_seeds/ < /dev/null || { echo "copy of $m seed failed"; continue; }
    here=$(md5sum < "$seed" | cut -c1-32)
    there=$($SSH $GADI "md5sum < $REMOTE/RYF_control/ensemble_seeds/$(basename $seed) | cut -c1-32")
    if [ "$here" != "$there" ]; then echo "$m: checksum mismatch ($here vs $there)"; continue; fi
    $SSH $GADI "mkdir -p $REMOTE/$m && printf '%s\n%s\n' $REMOTE/RYF_control/ensemble_seeds/$(basename $seed) $start_day > $REMOTE/$m/seed.txt"
    echo "$(date) $m: seed copied and checked"
done
echo "$(date) done"
