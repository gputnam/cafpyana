#!/bin/bash
# maplemp pipelines; see ../gumple/run_all_fast.sh. Runs from this directory.
cd "$(dirname "$(readlink -f "$0")")" || exit 1
output='/exp/sbnd/data/users/nrowe/sbn-rewgted-27/MAPLEMP/'
selection="gmpl.all_maplemp_cuts"
binning="1D"
source ../gumple/run_all_fast.sh
