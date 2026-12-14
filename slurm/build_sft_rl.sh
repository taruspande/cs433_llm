#!/bin/bash
### RUN ON JED ###
# Run on JED (CPU). Builds the larger SFT sources and the fixed RL problems, as two parallel jobs.
#   bash slurm/build_sft_rl.sh
# Check afterwards: ls $NANOCHAT_BASE_DIR/data/sft/*/manifest.json $NANOCHAT_BASE_DIR/data/rl/*/manifest.json
mkdir -p slurm/out
sbatch -J build_sft_big --cpus-per-task=4 --mem=16G --time=03:00:00 slurm/prepare_data.run --only tinygsm_100k,metamathqa_100k,magicoder
sbatch -J build_rl slurm/prepare_rl.run
