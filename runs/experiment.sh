#!/bin/bash
# =============================================================================
# CS-433 Project 2 (Option A): final experiment runner. Rebuilds the submitted model from scratch, end to end.
#
#   data (dedup + decontamination + manifests)  ->  fixed tokenizer (FineWeb)
#   ->  pretrain d12 for 5000 iterations on a math/code-heavy mixture (seed 42)
#   ->  SFT on GSM8K x8 + MBPP + TinyGSM 300k + MetaMathQA (full) + Magicoder + SmolTalk
#   ->  greedy evaluation on the validation suite  ->  package the submission
#
# No RL (it did not help on top of the final SFT, see tracker E13/E16/E19).
# Budget (from the logs of the same recipe): pretraining 67.6% + SFT 5.2% = ~72.8% of B = 3e18 FLOPs.
# Cost: data build is CPU only (several hours: the 64 FineMath shards and 10 CodeParrot shards are filtered);
# pretraining ~4h50m, SFT ~25 min, evaluation ~1 min on one L40S/A100 GPU.
#
#   bash runs/experiment.sh                      # 1 GPU
#   NPROC=4 bash runs/experiment.sh              # 4 GPUs on one node
#   SKIP_DATA=1 bash runs/experiment.sh          # data and tokenizer already built in $NANOCHAT_BASE_DIR
#   SKIP_PRETRAIN=1 bash runs/experiment.sh      # also reuse the base checkpoint $TAG
# =============================================================================
set -e
export OMP_NUM_THREADS=1
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
export NANOCHAT_SEED="${NANOCHAT_SEED:-42}"          # model init seed (the default of nanochat/common.py), fixed here explicitly
NPROC="${NPROC:-1}"
WANDB_RUN="${WANDB_RUN:-dummy}"
TAG="${TAG:-final_base}"                  # tag of the base checkpoint
SFT_TAG="${SFT_TAG:-final_sft}"           # tag of the SFT checkpoint
SKIP_DATA="${SKIP_DATA:-}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"
NUM_WORKERS="${NUM_WORKERS:-$(python3 -c 'import os;print(os.cpu_count() or 4)')}"
mkdir -p "$NANOCHAT_BASE_DIR" results

# Python environment (uv)
command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
[ -d ".venv" ] || uv venv
uv sync --extra gpu
source .venv/bin/activate

if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"; else LAUNCH="python -m"; SEP=""; fi

if [ -z "$SKIP_DATA" ] && [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Data: standard pipeline, see configs/data/final.json.
#   pretraining: fineweb (4 shards, fixed, the tokenizer's source), finemath_relevant_64, codeparrot_relevant_10
#                (rule-based filters, filters/finemath.py and filters/codeparrot.py; no model, so data_flops = 0)
#   SFT: gsm8k, mbpp, tinygsm_300k, metamathqa_full, magicoder, smoltalk (catalog post-training sets only)
python -m scripts.prepare_data --config configs/data/final.json --num-workers "$NUM_WORKERS"

# Tokenizer: the fixed one (BPE, 32K vocab, trained on fineweb), the same for every team (CPU, free)
[ -f "$NANOCHAT_BASE_DIR/tokenizer/tokenizer.pkl" ] || python -m scripts.tok_train
fi

if [ -z "$SKIP_PRETRAIN" ]; then
# -----------------------------------------------------------------------------
# Pretraining: d12 (110M scaling params), context 1024, 5000 iterations x 512 sequences x 1024 tokens (2.56B tokens),
# mixture fineweb 0.05 / finemath_relevant_64 0.6 / codeparrot_relevant_10 0.35  (configs/mixtures/pre_E.json)
$LAUNCH scripts.base_train $SEP \
    --depth=12 --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/pre_E.json \
    --num-iterations=5000 \
    --device-batch-size=32 \
    --model-tag=$TAG --run=$WANDB_RUN
fi

# -----------------------------------------------------------------------------
# SFT (one pass over the mixture; the weights are repetitions of each source):
#   gsm8k x8, mbpp x8, tinygsm_300k, metamathqa_full, magicoder, smoltalk
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG --output-tag=$SFT_TAG \
    --mixture="gsm8k:8,mbpp:8,tinygsm_300k:1,metamathqa_full:1,magicoder:1,smoltalk:1" \
    --device-batch-size=32 \
    --val-every=0 --save-every=-1 \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report
$LAUNCH scripts.evaluate $SEP --model sft:$SFT_TAG --output results/${SFT_TAG}.json

# Package the submission (then fill in submission/data_card.json)
python -m scripts.make_submission --model sft:$SFT_TAG --runner runs/experiment.sh --data-card configs/data_card.json --out submission
