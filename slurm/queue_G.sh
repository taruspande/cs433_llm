#!/bin/bash
# Run on KUMA after the v2 data is rsynced there (tracker E26): 3 pretrainings (5000 it, seed 42) + chained full_gsm8k8 SFT.
#   bash slurm/queue_G.sh
cd /scratch/$USER/cs433_llm
MIX="gsm8k:8,mbpp:8,tinygsm_300k:1,metamathqa_full:1,magicoder:1,smoltalk:1"
for t in G Gm Gc; do
  P=$(sbatch --parsable --exclude=kl020 -J pre$t slurm/pretrain_long.run configs/mixtures/pre_$t.json pre$t 5000)
  S=$(sbatch --parsable --exclude=kl020 --dependency=afterok:$P -J full_gsm8k8_pre$t slurm/sft_one.run pre$t full_gsm8k8 "$MIX" 32)
  echo "pre$t pretrain=$P sft=$S"
done
