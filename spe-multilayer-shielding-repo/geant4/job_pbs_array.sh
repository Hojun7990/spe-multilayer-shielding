#!/bin/bash
#PBS -N g4array
#PBS -l select=1:ncpus=1:mem=4gb
#PBS -l walltime=02:00:00
#PBS -o g4array.out
#PBS -j oe

# 캠페인 배열 잡 — 태스크 1개 = run 매크로 1개 (단일스레드 → ncpus=1)
# 인덱스 i = 정렬된 매크로 목록의 i번째 파일 (run 번호가 비연속이어도 안전)
# 제출: qsub -J 1-<파일수> -v TIER=T1 job_pbs_array.sh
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
