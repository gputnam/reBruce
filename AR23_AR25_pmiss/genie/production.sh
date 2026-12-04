#!/bin/bash
# 25k-event chunks: nu_mu runs 10-17 (200k), nu_mu-bar runs 20-23 (100k), per tune; 3 in parallel
W=/exp/icarus/data/users/gputnam/AR23-AR25-pmiss
IMG=/cvmfs/singularity.opensciencegrid.org/fermilab/fnal-dev-sl7:latest
{ for T in AR23_20i_00_000 AR25_20i_00_000; do
    for R in 10 11 12 13 14 15 16 17; do echo "$T 14 25000 $R"; done
    for R in 20 21 22 23; do echo "$T -14 25000 $R"; done
  done; } | xargs -P 3 -L 1 sh -c "apptainer exec -B /cvmfs,/exp $IMG bash $W/genie_job.sh \$0 \$1 \$2 \$3; echo \"done \$0 \$1 \$3 rc=\$?\" >> $W/production.log"
echo ALLDONE >> $W/production.log
