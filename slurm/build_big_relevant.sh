#!/bin/bash
### RUN ON JED ###
# Build the larger task-relevant math/code sources, run on JED (CPU). One job per source, in parallel.
#   bash slurm/build_big_relevant.sh
# Then check:  ls $NANOCHAT_BASE_DIR/data/*/manifest.json   (finemath_relevant_20, codeparrot_relevant_10)
mkdir -p slurm/out
for s in finemath_relevant_20 codeparrot_relevant_10; do
  sbatch -J "build_$s" --cpus-per-task=4 --mem=16G --time=04:00:00 slurm/prepare_data.run --only "$s"
done
