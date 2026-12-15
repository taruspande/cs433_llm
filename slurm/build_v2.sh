#!/bin/bash
# Run on JED. Builds the v2 filtered sources (density-based finemath, MBPP-like codeparrot), tracker E26.
#   bash slurm/build_v2.sh
mkdir -p slurm/out
for s in finemath_v2_64 codeparrot_v2_10; do
  sbatch -J "build_$s" --cpus-per-task=4 --mem=16G --time=05:00:00 slurm/prepare_data.run --only "$s"
done
