#!/bin/bash
# Keep only the LAST checkpoint step in every SFT and RL checkpoint folder (frees disk).
#   bash slurm/prune_ckpts.sh          # dry run: prints what it would delete and the size
#   DO=1 bash slurm/prune_ckpts.sh     # actually delete
ROOT="${NANOCHAT_BASE_DIR:-/scratch/$USER/cs433_llm/nanochat_data}"
python3 - "$ROOT" "${DO:-0}" <<'PY'
import os, re, sys, glob
root, do = sys.argv[1], sys.argv[2] == "1"
total = 0
for d in sorted(glob.glob(f"{root}/chatsft_checkpoints/*") + glob.glob(f"{root}/chatrl_checkpoints/*")):
    steps = sorted({int(m.group(1)) for f in os.listdir(d) for m in [re.match(r"model_(\d+)\.pt$", f)] if m})
    if len(steps) < 2: continue
    last = steps[-1]
    for f in os.listdir(d):
        m = re.match(r"(?:model|optim|meta)_(\d+)", f)
        if m and int(m.group(1)) != last:
            p = os.path.join(d, f); total += os.path.getsize(p)
            if do: os.remove(p)
    print(f"{os.path.basename(d)}: keep step {last}, drop {len(steps)-1} older")
print(("deleted" if do else "would delete") + f" {total/1e9:.0f} GB")
PY
