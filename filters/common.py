import hashlib, re
import numpy as np

# more rows per band makes the filter stricter
NUM_PERM, BANDS = 128, 16                 # 16 bands x 8 rows -> threshold ~70% overlab, reliable removal over ~80% overlap
ROWS = NUM_PERM // BANDS
_P = (1 << 61) - 1
_rng = np.random.default_rng(0)
_A = _rng.integers(1, _P, NUM_PERM, dtype=np.uint64)
_B = _rng.integers(0, _P, NUM_PERM, dtype=np.uint64)
_seen = [set() for _ in range(BANDS)]     # state kept across calls (filters run in one process)

def _signature(text, n=5):
    words = re.findall(r"\w+", text.lower())
    grams = {" ".join(words[i:i + n]) for i in range(max(1, len(words) - n + 1))}
    h = np.array([int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "little") >> 3
                  for g in grams], dtype=np.uint64)
    return ((np.outer(h, _A) + _B) % _P).min(axis=0)  # one min-hash per permutation

def near_dedup(document, record):
    """Keep a document unless it is a near-duplicate of one already kept."""
    sig = _signature(document)
    keys = [hash(sig[b * ROWS:(b + 1) * ROWS].tobytes()) for b in range(BANDS)]
    if any(k in _seen[b] for b, k in enumerate(keys)):
        return False
    for b, k in enumerate(keys):
        _seen[b].add(k)
    return True