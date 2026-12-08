#!/bin/bash
# Run once on a Gadi login node. Makes one flat folder of links to the JRA55-do v1.5.0 files on
# /g/data/qv56, because NumericalEarth's MultiYearJRA55 looks for every file in a single folder.
# The links take no space; the data stays in qv56. The member jobs point JRA55_IAF_DIR at this folder.
# The river/iceberg outlet masks (outlet_mask_*.jld2) are cached in the same folder by the first job,
# or can be copied from Spartan's forcing folder to save a few minutes.
set -eu
SRC=/g/data/qv56/replicas/input4MIPs/CMIP6/OMIP/MRI/MRI-JRA55-do-1-5-0
DEST=${1:-/g/data/e14/txs156/ne-runs/data/JRA55-do-1-5-0}
mkdir -p $DEST
n=0
for v in atmos/3hrPt/{tas,huss,psl,uas,vas} atmos/3hr/{prra,prsn,rlds,rsds} land/day/friver landIce/day/licalvf; do
    d=$(ls -d $SRC/$v/gr/v* | tail -1)      # newest version folder
    for f in $d/*.nc; do ln -sfn $f $DEST/$(basename $f); n=$((n + 1)); done
done
echo "$n links in $DEST"
