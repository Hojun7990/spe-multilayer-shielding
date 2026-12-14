#!/bin/bash
#PBS -N g4single
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=02:00:00
#PBS -o g4single.out
#PBS -j oe

# 단일 케이스 실행 (스모크 테스트/개별 검증용)
# 제출: qsub -v MACRO=macros/run_smoke.mac job_pbs_single.sh
set -e
cd "$PBS_O_WORKDIR"

module load gcc-10.2.0/10.2.0
source "$HOME/geant4-toolkit/install/bin/geant4.sh"

MACRO=${MACRO:-macros/run_smoke.mac}
echo "Running $MACRO"
md5sum build/shielding
./build/shielding "$MACRO"
echo "=== SINGLE DONE ==="
