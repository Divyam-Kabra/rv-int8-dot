#!/usr/bin/env bash
# Builds the Spike RISC-V ISA simulator from source (Ubuntu/Debian).
# Usage: scripts/build_spike.sh [prefix]     (default prefix: $HOME/spike-install)
# Then:  export SPIKE_PREFIX=<prefix> && python3 scripts/run_all.py
set -euo pipefail
PREFIX="${1:-$HOME/spike-install}"
sudo apt-get install -y device-tree-compiler libboost-regex-dev libboost-system-dev build-essential clang lld llvm
git clone --depth 1 https://github.com/riscv-software-src/riscv-isa-sim.git spike-src
cd spike-src
git submodule update --init --depth 1       # berkeley-softfloat-3
mkdir build && cd build
../configure --prefix="$PREFIX"
make -j"$(nproc)"
make install
echo "Spike installed to $PREFIX"
