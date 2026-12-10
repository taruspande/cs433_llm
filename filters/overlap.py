"""How many documents two filtered sources share.

Usage (from the cs433_llm folder on the cluster, with the venv active):
    python overlap.py codeparrot_dedup codeparrot_clean --base codeparrot

Compares train + val documents by exact text (SHA-1 of the text), so the val
hold-out, which differs per source, does not skew the overlap. With --base it
also splits the base source into the four groups (in both / only A / only B /
in neither). Read-only: it only reads data/<name>/{train,val}/*.parquet and
manifest.json under $NANOCHAT_BASE_DIR. Memory is about 50 bytes per document.
"""
import argparse, glob, hashlib, json, os
import pyarrow.parquet as pq

root = os.path.join(os.environ.get("NANOCHAT_BASE_DIR", os.path.expanduser("~/.cache/nanochat")), "data")


def doc_hashes(name):
    files = sorted(glob.glob(os.path.join(root, name, "train", "*.parquet")) +
                   glob.glob(os.path.join(root, name, "val", "*.parquet")))
    if not files:
        raise SystemExit(f"no parquet files for '{name}' under {root}/{name}")
    hashes = set()
    for path in files:
        pf = pq.ParquetFile(path)
        for i in range(pf.num_row_groups):
            for text in pf.read_row_group(i, columns=["text"]).column(0).to_pylist():
                hashes.add(hashlib.sha1(text.encode("utf-8")).digest())
    return hashes


def train_chars(name):
    path = os.path.join(root, name, "manifest.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f).get("train_chars")
    return None


p = argparse.ArgumentParser()
p.add_argument("a")
p.add_argument("b")
p.add_argument("--base", help="unfiltered source, e.g. codeparrot")
args = p.parse_args()

A, B = doc_hashes(args.a), doc_hashes(args.b)
both = len(A & B)
print(f"{args.a}: {len(A):,} docs, train_chars={train_chars(args.a)}")
print(f"{args.b}: {len(B):,} docs, train_chars={train_chars(args.b)}")
print(f"in both:          {both:,}")
print(f"  share of {args.a}: {both / len(A):.1%}")
print(f"  share of {args.b}: {both / len(B):.1%}")
print(f"only in {args.a}: {len(A - B):,}")
print(f"only in {args.b}: {len(B - A):,}")
print(f"Jaccard:          {both / len(A | B):.3f}")

if args.base:
    base = doc_hashes(args.base)
    n = len(base)
    print(f"\n{args.base}: {n:,} docs, train_chars={train_chars(args.base)}")
    for label, count in [(f"kept by both", len(base & A & B)),
                         (f"kept by {args.a} only", len((base & A) - B)),
                         (f"kept by {args.b} only", len((base & B) - A)),
                         (f"removed by both", len(base - A - B))]:
        print(f"  {label:<32} {count:>9,}  ({count / n:.1%})")
    # if both filters were independent, this many docs would be kept by both
    exp = len(base & A) * len(base & B) / n
    print(f"  expected 'kept by both' if independent: {exp:,.0f} ({exp / n:.1%})")