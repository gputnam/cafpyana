#!/bin/bash
# maplenp pipelines; see ../gumple/run_all_fast.sh. Runs from this directory.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
output='/exp/sbnd/data/users/nrowe/sbn-rewgted-27/MAPLENP/'
selection="gmpl.all_maplenp_cuts"
binning="2D"
source ../gumple/run_all_fast.sh
