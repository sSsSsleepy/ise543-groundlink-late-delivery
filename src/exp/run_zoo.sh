#!/usr/bin/env bash
# usage: run_zoo.sh <parallel jobs> <threads per job> <config...>
cd "$(dirname "$0")"
P=$1; NT=$2; shift 2
printf "%s\n" "$@" | xargs -P "$P" -I{} sh -c "../../.venv/bin/python zoo.py {} $NT > ../../out/zoo_{}.log 2>&1"
echo ALL_DONE
