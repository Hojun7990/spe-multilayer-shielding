#!/bin/bash
#PBS -N g4hin
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=10:00:00
#PBS -o g4hin.out
#PBS -j oe

# T10 배열 잡 — 10^6 입자 경계셀 재계산용 (기존 job_pbs_array.sh의 2h로는 부족할 수 있어 10h)
# 제출: qsub -J 1-164 -v TIER=T10 job_pbs_array_hin.sh
set -e
cd "$PBS_O_WORKDIR"

module load gcc-10.2.0/10.2.0
source "$HOME/geant4-toolkit/install/bin/geant4.sh"

MACRO=$(ls macros/runs/$TIER/run_*.mac | sort | sed -n "${PBS_ARRAY_INDEX}p")
[ -z "$MACRO" ] && { echo "skip index $PBS_ARRAY_INDEX (no macro)"; exit 0; }
echo "[$PBS_ARRAY_INDEX] $MACRO"
md5sum build/shielding

./build/shielding "$MACRO"
echo "=== $MACRO DONE ==="
