#!/bin/sh
# usage: check_isa.sh <objdump> <object file> <none|some>
# Disassembles one object file and looks for 256/512-bit registers. The scalar TU must have none
# (so "scalar" really runs on any x86-64-v2 CPU); the AVX2 TU must have some (positive control, so the
# check cannot pass just because objdump printed nothing).
n=$("$1" -d --no-show-raw-insn "$2" | grep -c -E '%[yz]mm[0-9]')
echo "$2: $n instructions touching ymm/zmm"
if [ "$3" = none ]; then [ "$n" -eq 0 ]; else [ "$n" -gt 0 ]; fi
