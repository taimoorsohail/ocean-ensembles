# Free space on the project disk, for the IAF job scripts (sourced by hold_members.sh and iaf_member_job.sh).
# A run stops cleanly when the disk has less than DISK_STOP_GB free (IAF_sxtdeg_member.jl, default 100 GB);
# a new run starts only when at least DISK_RESUME_GB are free (default 200 GB), so the storage watcher has
# made room first and runs do not stop and start over and over.
DISK_PATH=/data/gpfs/projects/punim2499
DISK_RESUME_GB=${DISK_RESUME_GB:-200}
free_gb() { df -BG --output=avail $DISK_PATH | tail -1 | tr -dc 0-9; }
disk_ok() { [ "$(free_gb)" -ge $DISK_RESUME_GB ]; }
