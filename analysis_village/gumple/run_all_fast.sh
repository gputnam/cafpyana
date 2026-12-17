#!/bin/bash
# Shared driver for the maplemp/maplenp/gump pipelines. Sourced by the
# run_all_<name>_fast.sh wrappers, which cd to their own directory (the spline
# directory is relative to it) and set gray_prefix, output, selection and binning.
# gray_prefix (the directory holding the input .df files) has no default: the
# wrappers take it as their first argument or from $GRAY_PREFIX, e.g.
#   ./run_all_gump_fast.sh /exp/sbnd/data/users/gputnam/GUMPLE/sbn-rewgted-28/
#  * one job queue (xargs -P); jobs that don't need the detvar maps start at once,
#    the spline MC jobs are queued when rwt_map.py finishes; largest inputs first
#  * per-job logs and /usr/bin/time -v (wall time, max RSS) in ${output}logs/
# Tunables: JOBS=12 MAP_JOBS=4 VAR_JOBS=4 FD_JOBS=8 SKIP_MAPS=1 (reuse existing maps)

if [ -z "$gray_prefix" ]; then
    echo "error: no gray_prefix given; usage: $(basename "$0") <gray_prefix>  (or set GRAY_PREFIX)" >&2
    exit 1
fi
gray_prefix="${gray_prefix%/}/"  # inputs are built as ${gray_prefix}<name>.df
[ -d "$gray_prefix" ] || { echo "error: gray_prefix $gray_prefix is not a directory" >&2; exit 1; }
gumple_prefix='../gumple/'
splinedir="${selection#*.}"
JOBS=${JOBS:-4}; MAP_JOBS=${MAP_JOBS:-3}; VAR_JOBS=${VAR_JOBS:-3}; SKIP_MAPS=${SKIP_MAPS:-0}
# loaddf cache on local disk (reading it from /exp made the map step several times
# slower). /scratch is per machine; delete the directory to force a rebuild.
CACHE_DIR=/scratch/nrowe/loaddf_cache/
LOGDIR="${output}logs"
mkdir -p "$CACHE_DIR" "$LOGDIR"
export gumple_prefix selection splinedir LOGDIR CACHE_DIR

# One job = "<input .df> <output .root> <pipeline flags...>"
run_one() {
    local in=$1 out=$2; shift 2
    local name; name=$(basename "$out" .root)
    if /usr/bin/time -v -o "$LOGDIR/$name.time" python3 "${gumple_prefix}run_gumple_pipeline.py" \
        -s "$selection" -i "$in" -o "$out" --cache-dir "$CACHE_DIR" "$@" > "$LOGDIR/$name.log" 2>&1; then
        echo "[done]   $name  $(grep -E 'Elapsed|Maximum resident' "$LOGDIR/$name.time" | tr -s ' ' | tr '\n' ' ')"
    else
        echo "[FAILED] $name  (see $LOGDIR/$name.log)"
    fi
}
export -f run_one

emit() {  # emit <input> <output stem> <flags...>  ->  "<size> <input> <output> <flags>"
    local in=$1 stem=$2; shift 2
    [ -e "$in" ] || { echo "missing input $in" >&2; return; }
    echo "$(stat -c %s "$in") $in ${output}${stem}_sbruce.root $*"
}
by_size() { sort -rn | cut -d' ' -f2-; }

nospline_jobs() {  # data, dirt, alternative generators
    local g=$gray_prefix
    {
    emit ${g}ICARUS_SpringRun2BNBOff_unblind.df   ICARUS_SpringRun2BNBOff_unblind   -c data -q --offbeampot
    emit ${g}ICARUS_SpringRun4BNBOff_ReCAF2026.df ICARUS_SpringRun4BNBOff_unblind   -c data -q --offbeampot
    emit ${g}SBND_SpringBNBOffData.df             SBND_SpringBNBOffData             -c data -q --offbeampot
    emit ${g}SBND_SpringBNBData_FixedDev.df       SBND_SpringBNBData_Fixed_Dev      -c data -q -b
    emit ${g}ICARUS_SpringRun2BNB_unblind.df      ICARUS_SpringRun2BNB_unblind      -c data -q -b
    emit ${g}ICARUS_SpringRun4BNB_unblind.df      ICARUS_SpringRun4BNB_unblind      -c data -q -b
    emit ${g}SBND_SpringBNBData_FullOnBeam.df     SBND_SpringBNBData_FullOnBeam     -c data -q -b
    emit ${g}ICARUS_SpringRun2BNB_FullOnBeam.df   ICARUS_SpringRun2BNB_FullOnBeam   -c data -q -b
    emit ${g}ICARUS_SpringRun4BNB_ReCAF2026.df    ICARUS_SpringRun4BNB_FullOnBeam   -c data -q -b
    emit ${g}ICARUSRun4_Spring_Overlay_Dirt.df    ICARUSRun4_Spring_Overlay_Dirt    -c mc
    emit ${g}ICARUSRun2_Spring_Overlay_Dirt.df    ICARUSRun2_Spring_Overlay_Dirt    -c mc
    emit ${g}SBND_SpringLowEMC.df                 SBND_SpringLowEMC                 -c mc
    emit ${g}SBNDAr25.df                          SBNDAr25                          -c mc
    emit ${g}ICARUSRun4_AR25.df                   ICARUSRun4_AR25                   -c mc
    emit ${g}SBNDGIBUU.df                         SBNDGIBUU                         -c mc
    emit ${g}ICARUSRun4_GIBUU.df                  ICARUSRun4_GIBUU                  -c mc
    } | by_size
}

spline_jobs() {  # MC with weights + detvar splines
    for f in ${gray_prefix}SBNDMCCV_*.df ${gray_prefix}ICARUSRun4_SpringMCOverlay_rewgt_*.df \
             ${gray_prefix}ICARUSRun2_SpringMCOverlay_rewgt_*.df; do
        emit "$f" "$(basename "$f" .df)" -c mc -w -f "$splinedir"
    done | by_size
}

make_maps() {
    [ "$SKIP_MAPS" = 1 ] && { echo "[maps]   skipped (SKIP_MAPS=1)" >&2; return 0; }
    echo "[maps]   rwt_map.py started" >&2
    /usr/bin/time -v -o "$LOGDIR/rwt_map.time" python3 ${gumple_prefix}rwt_map.py -t -s ${selection} \
        -o ${splinedir} --treeoutdir ${output} -d ${gray_prefix} -j ${MAP_JOBS} --var-jobs ${VAR_JOBS} \
        --cache-dir "$CACHE_DIR" -b "${binning}" > "$LOGDIR/rwt_map.log" 2>&1
}

echo "=== $(date) starting, JOBS=$JOBS ==="
echo "    input:  $gray_prefix"
echo "    output: $output"
# xargs reads lazily: the no-spline jobs start while rwt_map runs, the spline
# jobs are only printed (and started) once the maps exist.
{
    nospline_jobs
    if make_maps; then spline_jobs
    else echo "[FAILED] rwt_map.py (see $LOGDIR/rwt_map.log); spline MC jobs not queued" >&2; fi
} | xargs -P "$JOBS" -L 1 bash -c 'run_one "$@"' _
echo "=== $(date) all sbruce jobs finished ==="

FD_JOBS=${FD_JOBS:-8} ${gumple_prefix}run_all.sh "$output" "$output/FD/"
echo "=== $(date) done ==="
