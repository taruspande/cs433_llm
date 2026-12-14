#!/bin/bash
### RUN ON KUMA ###
# Queue the data ablation: every mixture x every seed, one 1-GPU job each.
# Usage (from the repo root on the cluster):  bash slurm/submit_ablation.sh
#   SEEDS="0 1 2" MIXES="abl_control abl_webclean" bash slurm/submit_ablation.sh   # override
#   DRY=1 bash slurm/submit_ablation.sh                                             # print only
# Needs the data built first (slurm/prepare_data.run) and the tokenizer trained (slurm/tok_train.run).
MIXES="${MIXES:-abl_control abl_webclean abl_math40 abl_mathclean abl_codeclean}"
SEEDS="${SEEDS:-0 1 2}"
mkdir -p slurm/out
for m in $MIXES; do
  for s in $SEEDS; do
    tag="${m}_s${s}"                      # checkpoint name and result file
    cmd=(sbatch -J "$tag" --export=ALL,NANOCHAT_SEED=$s slurm/experiment_data.run "configs/mixtures/$m.json" "$tag")
    if [ -n "$DRY" ]; then echo "${cmd[@]}"; else "${cmd[@]}"; fi
  done
done
