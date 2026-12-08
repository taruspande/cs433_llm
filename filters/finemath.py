import re
from collections import Counter

WORD_PROBLEM = ("how many", "how much", "total", "each", "per", "left", "cost", "$",
                "altogether", "remaining", "times as", "more than", "less than")
SOLUTION = ("solution", "answer", "therefore", "so the", "step")
LATEX = re.compile(r"\\(frac|int|sum|lim|begin|mathbb|partial|infty)")

def is_clean(document, _record):
    words = document.split()
    if not 100 <= len(words) <= 20_000: return False                                        # keep documents with 100-20k words
    lines = [l.strip() for l in document.splitlines() if l.strip()]
    if Counter(lines).most_common(1)[0][1] / len(lines) > 0.3: return False                 # keep documents where the most common line appears at most 30% of the time
    return len(re.findall(r"\d", document)) / len(document) >= 0.01                         # keep documents where at least 1% of characters are digits

def is_relevant(document, _record):
    low = document.lower()
    if len(LATEX.findall(document)) / max(1, len(document.split())) > 0.02: return False    # keep documents where at most 2% of words contain LaTeX (exclude advanced problems)

    hits = sum(low.count(w) for w in WORD_PROBLEM) + sum(low.count(w) for w in SOLUTION)
    return hits >= 5                                                                        # keep documents with word problems and worked solutions

def quality(document, record):
    return is_clean(document, record) and is_relevant(document, record)