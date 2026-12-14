#!/bin/bash
#SBATCH -p gpu-h100,gpu-a100
#SBATCH -N 2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:3
#SBATCH -c 12
#SBATCH --mem=240G
#SBATCH --time=7-00:00:00
#SBATCH --output=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles/outputs/IAF_logs/%x_%j.out
#
# A 7-day, 6-GPU job (3 GPUs on each of 2 nodes) running six IAF members, one per GPU, with hold_members.sh.
# Spartan allows 2 running 7-day jobs per user and 12 H100 GPUs per user (48 A100), so two of these jobs
# give 12 GPUs; either partition is accepted (all GPUs are 80 GB).
#
# The members are read when the job starts, from outputs/IAF_logs/hold_plan_<plan>.txt (pass PLAN with
# sbatch --export=PLAN=A): line 1 lists the 3 member numbers for the first node, line 2 the 3 for the second,
# e.g. "3 4 5" and "13 14 6". The plan can be edited until the job starts. Each line may have fewer numbers;
# the word "control" is not handled here (the control is run by hand in an interactive hold).
# Each job, when it starts, submits the next one (see hold_members.sh), so a 7-day job is always queued.
set -u
PLAN=${PLAN:?pass PLAN, e.g. sbatch --export=PLAN=A iaf_hold_job.sh}
ROOT=/data/gpfs/projects/punim2499/taimoor/gadi-ensembles
PLANFILE=$ROOT/outputs/IAF_logs/hold_plan_$PLAN.txt
mapfile -t nodes < <(scontrol show hostnames $SLURM_JOB_NODELIST)
# PLAN=auto (used by the holds that each hold submits when it starts): no plan file; hold_members.sh fills
# each node with the free members, least advanced first.
if [ "$PLAN" = auto ]; then lines=("" ""); else
    [ -s $PLANFILE ] || { echo "no plan file $PLANFILE"; exit 1; }
    mapfile -t lines < $PLANFILE
fi
echo "$(date) job $SLURM_JOB_ID plan $PLAN on ${nodes[*]}: node 1 [${lines[0]:-}] node 2 [${lines[1]:-}]"

# A member still waiting in the 4-hour chain moves into this job: its pending chain job is cancelled. A member
# whose chain job is already running is left out of this job (it carries on in the chain).
for k in 0 1; do
    keep=()
    for n in ${lines[$k]:-}; do
        m=$(printf 'IAF_m%02d' $n)
        if squeue -h -u $USER -n $m -t RUNNING -o %i | grep -q .; then
            echo "$m is running in the 4-hour chain; left out of this job"; continue
        fi
        for j in $(squeue -h -u $USER -n $m -t PENDING -o %i); do scancel $j && echo "$m: cancelled pending chain job $j"; done
        keep+=($n)
    done
    lines[$k]="${keep[*]}"
done

# One job step per node, each with that node's 3 GPUs, running hold_members.sh for that node's members
# (--cpu-bind=none: without it Slurm refuses to start the step, "Unable to satisfy cpu bind request")
for k in 0 1; do
    members=${lines[$k]:-}    # may be empty: hold_members.sh fills the node's free GPUs
    srun -N1 -n1 -w ${nodes[$k]} --gres=gpu:3 -c 12 --mem=0 --exact --cpu-bind=none \
        bash $ROOT/experiments/iaf/hold_members.sh $SLURM_JOB_ID $members \
        > $ROOT/outputs/IAF_logs/hold_${SLURM_JOB_ID}_node$((k + 1)).log 2>&1 &
done
wait
echo "$(date) job $SLURM_JOB_ID: all members stopped"
