"""Plot the mixture experiments from their slurm logs.
Usage: python plot_runs.py slurm/experiment_data_*.out   (writes PNGs to ./figures/out)"""
import re, sys, os
import matplotlib.pyplot as plt
import numpy as np

STEP = re.compile(r"^step (\d+)(/\d+)? .*?\| loss: ([\d.]+)")
VAL = re.compile(r"^Step (\d+) \| Validation bpb: ([\d.]+)")
SCORE = re.compile(r"^\s+(code/mbpp_easy|math/gsm8k_easy|FINAL SCORE):\s+([\d.]+)")

def parse(path):
    r = dict(pre=[], sft=[], pre_val=[], sft_val=[], score={})
    stage, final_eval = "pre", False
    for line in open(path, errors="ignore"):
        if line.startswith("Held-out val mixture"): stage = "sft"
        if line.startswith("Evaluating on"): final_eval = True   # official eval after SFT
        if m := STEP.match(line):
            r["pre" if m.group(2) else "sft"].append((int(m.group(1)), float(m.group(3))))
        elif m := VAL.match(line):
            r[f"{stage}_val"].append((int(m.group(1)), float(m.group(2))))
        elif final_eval and (m := SCORE.match(line)):
            r["score"][m.group(1)] = float(m.group(2))
    return r

def name(path):
    return os.path.basename(path).removesuffix(".out").removeprefix("experiment_data_")

runs = {name(p): parse(p) for p in sys.argv[1:]}
os.makedirs("figures/out", exist_ok=True)

def curve(key, title, ylabel, fname, marker=None, smooth=1):
    plt.figure(figsize=(7, 4.5))
    for n, r in runs.items():
        x, y = zip(*r[key]) if r[key] else ([], [])
        y = np.array(y)
        if smooth > 1 and len(y) > smooth:
            y = np.convolve(y, np.ones(smooth) / smooth, mode="valid"); x = x[smooth - 1:]
        plt.plot(x, y, marker=marker, label=n)
    plt.title(title); plt.xlabel("step"); plt.ylabel(ylabel); plt.legend(); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"figures/out/{fname}", dpi=150); plt.close()

curve("pre", "Pretraining loss", "train loss (smoothed)", "pretrain_loss.png", smooth=20)
curve("pre_val", "Pretraining validation bpb", "bpb", "pretrain_val_bpb.png", marker="o")
curve("sft", "SFT loss", "train loss (smoothed)", "sft_loss.png", smooth=5)
curve("sft_val", "SFT validation bpb", "bpb", "sft_val_bpb.png", marker="o")

keys = [("code/mbpp_easy", "MBPP %"), ("math/gsm8k_easy", "GSM8K %"), ("FINAL SCORE", "Final score")]
names, w = list(runs), 0.8 / len(runs)
plt.figure(figsize=(7, 4.5))
for i, n in enumerate(names):
    vals = [runs[n]["score"].get(k, 0) for k, _ in keys]
    bars = plt.bar(np.arange(len(keys)) + i * w, vals, w, label=n)
    plt.bar_label(bars, fmt="%.1f", fontsize=8)
plt.xticks(np.arange(len(keys)) + w * (len(names) - 1) / 2, [l for _, l in keys])
plt.title("Validation suite after SFT"); plt.legend(); plt.grid(axis="y", alpha=.3)
plt.tight_layout(); plt.savefig("figures/out/scores.png", dpi=150); plt.close()

for n, r in runs.items():
    print(f"{n:10s} pre bpb {r['pre_val'][-1][1]:.4f} | sft bpb {r['sft_val'][-1][1]:.4f} | {r['score']}")