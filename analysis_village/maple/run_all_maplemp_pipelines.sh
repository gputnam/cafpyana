#!/bin/bash

# Define the absolute input storage directories
gray_prefix='/exp/sbnd/data/users/gputnam/GUMPLE/sbn-rewgted-27/'
gumple_prefix='../gumple/'
output='/exp/sbnd/data/users/nrowe/sbn-rewgted-27/MAPLEMP/'
MAX_JOBS=8
# Per-split loaddf cache shared by rwt_map.py and run_gumple_pipeline.py. The
# rwt_map CV loads are the same in the maplemp, maplenp and gump pipelines, so
# whichever runs first fills the cache for the others. Delete the directory to
# force a full rebuild (it is also rebuilt automatically when the inputs, the
# cuts, loaddf.py or the detvar maps change).
export LOADDF_CACHE_DIR=${LOADDF_CACHE_DIR:-/exp/sbnd/data/users/nrowe/loaddf_cache/}

# Navigate to the working directory context
echo "========================================================"
echo " Starting GUMP TTree Processing Batch Run...            "
echo "========================================================"

echo "Remaking det var maps..."
selection="gmpl.all_maplemp_cuts"
splinedir="${selection#*.}"

python3 ${gumple_prefix}rwt_map.py -t -s ${selection} -o ${splinedir} --treeoutdir ${output} -d ${gray_prefix} -j 2 -b "1D"

### 1. SBND MC (20 files, 0 to 9)
echo "--> Staging SBND Spring MC Files..."
for file in ${gray_prefix}SBNDMCCV_*.df
do
    while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
        sleep 10 # Check every 2 seconds
    done

    filename=$(basename "$file")
    i="${filename#SBNDMCCV_}"
    i="${i%.df}"

    echo "Launching SBND MC Step $i"
    python3 ${gumple_prefix}/run_gumple_pipeline.py \
        -c mc \
        -w \
        -f ${splinedir} \
	-s ${selection} \
        -i ${gray_prefix}SBNDMCCV_${i}.df \
        -o ${output}SBNDMCCV_${i}_sbruce.root &
done

### 4. ICARUS Run 2 OffBeam
echo "--> Launching ICARUS Run 2 OffBeam Data..."

python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -q \
    --offbeampot \
    -f ${splinedir} \
    -s ${selection} \
    -i ${gray_prefix}ICARUS_SpringRun2BNBOff_unblind.df \
    -o ${output}ICARUS_SpringRun2BNBOff_unblind_sbruce.root &

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done

### 5. ICARUS Run 4 OffBeam
echo "--> Launching ICARUS Run 4 OffBeam Data..."

python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -q \
    --offbeampot \
    -s ${selection} \
    -i ${gray_prefix}ICARUS_SpringRun4BNBOff_ReCAF2026.df \
    -o ${output}ICARUS_SpringRun4BNBOff_unblind_sbruce.root &

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done
### 2. ICARUS Run 4 MC (10 files, 0 to 9)
echo "--> Staging ICARUS Run 4 MC Files..."
for file in ${gray_prefix}ICARUSRun4_SpringMCOverlay_rewgt_*.df
do
    while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
        sleep 10 # Check every 2 seconds
    done

    filename=$(basename "$file")
    i="${filename#ICARUSRun4_SpringMCOverlay_rewgt_}"
    i="${i%.df}"

    echo "Launching ICARUS Run 4 MC Step $i"
    python3 ${gumple_prefix}/run_gumple_pipeline.py \
        -c mc \
        -w \
        -f ${splinedir} \
	-s ${selection} \
        -i ${gray_prefix}ICARUSRun4_SpringMCOverlay_rewgt_${i}.df \
        -o ${output}ICARUSRun4_SpringMCOverlay_rewgt_${i}_sbruce.root &
done

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done

### 8. ICARUS Run 4 Dirt
echo "--> Launching ICARUS Run 4 Dirt..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c mc \
    -s ${selection} \
    -i ${gray_prefix}ICARUSRun4_Spring_Overlay_Dirt.df \
    -o ${output}ICARUSRun4_Spring_Overlay_Dirt_sbruce.root &

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done

### 9. SBND Dirt
echo "--> Launching SBND Dirt..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c mc \
    -s ${selection} \
    -i ${gray_prefix}SBND_SpringLowEMC.df \
    -o ${output}SBND_SpringLowEMC_sbruce.root &

### 2. ICARUS Run 2 MC (files, 0 to 3)
echo "--> Staging ICARUS Run 2 MC Files..."
for file in ${gray_prefix}ICARUSRun2_SpringMCOverlay_rewgt_*.df
do
    while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
        sleep 10 # Check every 2 seconds
    done

    filename=$(basename "$file")
    i="${filename#ICARUSRun2_SpringMCOverlay_rewgt_}"
    i="${i%.df}"

    echo "Launching ICARUS Run 4 MC Step $i"
    python3 ${gumple_prefix}/run_gumple_pipeline.py \
        -c mc \
        -w \
        -f ${splinedir} \
	-s ${selection} \
        -i ${gray_prefix}ICARUSRun2_SpringMCOverlay_rewgt_${i}.df \
        -o ${output}ICARUSRun2_SpringMCOverlay_rewgt_${i}_sbruce.root &
done

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done

### 6. SBND OffBeam
echo "--> Launching SBND OffBeam Data..."

python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -q \
    --offbeampot \
    -s ${selection} \
    -i ${gray_prefix}SBND_SpringBNBOffData.df \
    -o ${output}SBND_SpringBNBOffData_sbruce.root &

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done

### 7. ICARUS Run 2 Dirt
echo "--> Launching ICARUS Run 2 Dirt..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c mc \
    -s ${selection} \
    -i ${gray_prefix}ICARUSRun2_Spring_Overlay_Dirt.df \
    -o ${output}ICARUSRun2_Spring_Overlay_Dirt_sbruce.root &

wait

echo "--> Launching SBND OnBeam DevData..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -q \
    -b \
    -s ${selection} \
    -i ${gray_prefix}SBND_SpringBNBData_FixedDev.df \
    -o ${output}SBND_SpringBNBData_Fixed_Dev_sbruce.root &

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done

echo "--> Launching ICARUS Run 2 OnBeam DevData..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -q \
    -b \
    -s ${selection} \
    -i ${gray_prefix}ICARUS_SpringRun2BNB_unblind.df \
    -o ${output}ICARUS_SpringRun2BNB_unblind_sbruce.root &

while [ $(jobs -rp | wc -l) -ge $MAX_JOBS ]; do
    sleep 10 # Check every 2 seconds
done

echo "--> Launching ICARUS Run 4 OnBeam DevData..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -q \
    -b \
    -s ${selection} \
    -i ${gray_prefix}ICARUS_SpringRun4BNB_unblind.df \
    -o ${output}ICARUS_SpringRun4BNB_unblind_sbruce.root &

echo "--> Launching SBND OnBeam Full..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -b \
    -q \
    -s ${selection} \
    -i ${gray_prefix}SBND_SpringBNBData_FullOnBeam.df \
    -o ${output}SBND_SpringBNBData_FullOnBeam_sbruce.root &

echo "--> Launching ICARUS Run 2 OnBeam Full..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -b \
    -q \
    -s ${selection} \
    -i ${gray_prefix}ICARUS_SpringRun2BNB_FullOnBeam.df \
    -o ${output}ICARUS_SpringRun2BNB_FullOnBeam_sbruce.root &

echo "--> Launching ICARUS Run 4 OnBeam Full..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c data \
    -b \
    -q \
    -s ${selection} \
    -i ${gray_prefix}ICARUS_SpringRun4BNB_ReCAF2026.df \
    -o ${output}ICARUS_SpringRun4BNB_FullOnBeam_sbruce.root &


echo "--> Launching SBND Ar25..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c mc \
    -s ${selection} \
    -i ${gray_prefix}SBNDAr25.df \
    -o ${output}SBNDAr25_sbruce.root &

echo "--> Launching ICARUS Ar25..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c mc \
    -s ${selection} \
    -i ${gray_prefix}ICARUSRun4_AR25.df \
    -o ${output}ICARUSRun4_AR25_sbruce.root &

echo "--> Launching SBND GIBUU..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c mc \
    -s ${selection} \
    -i ${gray_prefix}SBNDGIBUU.df \
    -o ${output}SBNDGIBUU_sbruce.root &

echo "--> Launching ICARUS GIBUU..."
python3 ${gumple_prefix}/run_gumple_pipeline.py \
    -c mc \
    -s ${selection} \
    -i ${gray_prefix}ICARUSRun4_GIBUU.df \
    -o ${output}ICARUSRun4_GIBUU_sbruce.root &

wait

### This makes some copies of the sbruce files which have fake data weights attached
$gumple_prefix/run_all.sh $output $output/FD/
