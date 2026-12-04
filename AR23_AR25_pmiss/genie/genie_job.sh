#!/bin/bash
# usage: genie_job.sh TUNE PDG NEV RUN    (run inside fnal-dev-sl7 apptainer)
# GENIE v3_06_02_sbn4 (SBNSoftware/Generator tag, superset of the newest SBN branch)

TUNE=$1; PDG=$2; NEV=$3; RUN=$4
W=/exp/icarus/data/users/gputnam/AR23-AR25-pmiss
source /cvmfs/larsoft.opensciencegrid.org/products/setup
setup genie v3_06_02_sbn4 -q e26:prof
X=/cvmfs/larsoft.opensciencegrid.org/products/genie_xsec
case $TUNE in
  AR23_20i_00_000) SPL=$X/v3_06_00/NULL/AR2320i00000-k250-e1000/data/gxspl-NUsmall.xml ;;
  AR25_20i_00_000) SPL=$X/v3_06_02_sbn2/NULL/AR2520i00000-k250-e1000/data/gxspl-NUsmall.xml ;;
esac
if [ $PDG = 14 ]; then H=numu; else H=numubar; fi
OUT=$W/out/${TUNE}_${H}; mkdir -p $OUT; cd $OUT
gevgen -n $NEV -p $PDG -t 1000180400 -e 0.1,6 -f $W/flux_bnb.root,$H \
  --tune $TUNE --event-generator-list CCQE --cross-sections $SPL \
  --seed $((1000*RUN+PDG+100)) -r $RUN -o gntp.$RUN.ghep.root 2>&1 | grep -v -E "^\s*\|" | tail -400 > gevgen_$RUN.log
[ -f gntp.$RUN.ghep.root ] || exit 2
gntpc -i gntp.$RUN.ghep.root -f gst -o gst.$RUN.root > gntpc_$RUN.log 2>&1
[ -f gst.$RUN.root ] && rm -f gntp.$RUN.ghep.root
