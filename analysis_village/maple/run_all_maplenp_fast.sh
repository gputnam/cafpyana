#!/bin/bash
# usage: run_all_gump_fast.sh <gray_prefix>   (or set GRAY_PREFIX)
gray_prefix="${1:-${GRAY_PREFIX:-/exp/sbnd/data/users/gputnam/GUMPLE/sbn-rewgted-30/}}"
[ -n "$gray_prefix" ] && gray_prefix=$(realpath -m "$gray_prefix")  # before the cd, so relative paths work
cd "$(dirname "$(readlink -f "$0")")" || exit 1
output='/exp/sbnd/data/users/nrowe/sbn-rewgted-30-4-maria/MAPLENP/'
selection="gmpl.all_maplenp_cuts"
binning="2D"
source ../gumple/run_all_fast.sh
