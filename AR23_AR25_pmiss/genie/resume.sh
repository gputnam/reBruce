#!/bin/bash
# re-run the chunks production.sh did not finish (xargs exited early after 17 of 24)
W=/exp/icarus/data/users/gputnam/AR23-AR25-pmiss
IMG=/cvmfs/singularity.opensciencegrid.org/fermilab/fnal-dev-sl7:latest
run() { apptainer exec -B /cvmfs,/exp $IMG bash $W/genie_job.sh $1 $2 25000 $3; echo "done $1 $2 $3 rc=$?" >> $W/production.log; }
T=AR25_20i_00_000
( run $T 14 15; run $T -14 21; run $T -14 23 ) &
( run $T 14 16; run $T -14 22 ) &
( run $T 14 17; run $T -14 20 ) &
wait
echo ALLDONE2 >> $W/production.log
