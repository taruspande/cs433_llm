#!/bin/bash
# Queue every experiment in configs/sft_experiments.json as its own 1-GPU job (they run in parallel). Run on KUMA, repo root.
#   bash slurm/sft_sweep.sh                      # base tag from the json
#   BASE=preE_s1 bash slurm/sft_sweep.sh         # another base
#   DRY=1 bash slurm/sft_sweep.sh                # print only
CFG="${CFG:-configs/sft_experiments.json}"
BASE="${BASE:-$(python3 -c "import json;print(json.load(open('$CFG'))['base_model_tag'])")}"
BS=$(python3 -c "import json;print(json.load(open('$CFG'))['device_batch_size'])")
mkdir -p slurm/out
python3 -c "
import json
for e in json.load(open('$CFG'))['experiments']: print(e['name'] + '|' + e['mixture'] + '|' + e.get('args',''))" | while IFS='|' read -r name mix extra; do
  cmd=(sbatch -J "${name}_${BASE}" slurm/sft_one.run "$BASE" "$name" "$mix" "$BS" "$extra")
  if [ -n "$DRY" ]; then echo "${cmd[@]}"; else "${cmd[@]}"; fi
done
