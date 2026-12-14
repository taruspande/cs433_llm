#!/bin/bash
### RUN ON JED ###
# Run on JED. Builds finemath_relevant_64 (all 64 FineMath-4+ files, is_relevant filter). The 20-shard build took ~50 min.
#   bash slurm/build_finemath_64.sh
mkdir -p slurm/out
sbatch -J build_finemath_relevant_64 --cpus-per-task=4 --mem=16G --time=05:00:00 slurm/prepare_data.run --only finemath_relevant_64
