#!/bin/bash
# Builds the larger SFT sources tinygsm_300k and metamathqa_full (run on Jed, repo root).
mkdir -p slurm/out
sbatch -J build_sft_full --cpus-per-task=4 --mem=16G --time=03:00:00 slurm/prepare_data.run --only tinygsm_300k,metamathqa_full
