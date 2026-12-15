#!/bin/bash
# Builds tinygsm_all (the whole TinyGSM shard, no max_docs). Run on Jed, repo root.
mkdir -p slurm/out
sbatch -J build_sft_all --cpus-per-task=4 --mem=16G --time=03:00:00 slurm/prepare_data.run --only tinygsm_all
