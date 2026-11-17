#!/usr/bin/env bash
# run_all.sh <input_dir> <output_dir>: add reBruce fake-data weights to every sBruce file.
# Re-runs itself in a clean env so cafpyana's python/ROOT don't shadow reBruce's.
# FD_JOBS (default 8) files are processed in parallel.
[ -z "$_CLEAN" ] && exec env -i HOME="$HOME" USER="$USER" PATH=/usr/bin:/bin _CLEAN=1 FD_JOBS="${FD_JOBS:-8}" \
    bash --norc "$(readlink -f "$0")" "$(realpath -m "$1")" "$(realpath -m "$2")"

cd /exp/sbnd/app/users/nrowe/reBruce || exit 1
source /cvmfs/larsoft.opensciencegrid.org/spack-fnal-v1.1.1/opt/spack/linux-x86_64_v2/root-6.28.12-mtl4cffgcjsnavemel7ozwby2ua5ngzu/bin/thisroot.sh
source venv/bin/activate

mkdir -p "$2"
printf '%s\n' "$1"/*_sbruce.root | xargs -P "$FD_JOBS" -I{} sh -c '
    out="$1/$(basename "$2" .root)_fakedata.root"
    python reweight.py configs/all_calculators.yaml --input "$2" --output "$out" \
        --stl-vectors --skip-incomplete || cp "$2" "$out"' _ "$2" {}
