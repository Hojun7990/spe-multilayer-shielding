#!/bin/bash
#PBS -N g4build
#PBS -l select=1:ncpus=8:mem=16gb
#PBS -l walltime=06:00:00
#PBS -o g4build.out
#PBS -j oe

# Geant4 v11.2.2 툴킷 빌드 (8코어 = base_8 큐 상한)
set -e
cd "$PBS_O_WORKDIR"

module load gcc-10.2.0/10.2.0

TK=$HOME/geant4-toolkit
mkdir -p "$TK/build" "$TK/install"
cd "$TK/build"

cmake "$TK/src/geant4-v11.2.2" \
    -DCMAKE_INSTALL_PREFIX="$TK/install" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGEANT4_INSTALL_DATA=ON \
    -DGEANT4_BUILD_MULTITHREADED=ON

make -j8
make install
echo "=== BUILD DONE ==="
