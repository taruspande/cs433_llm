import re
from collections import Counter
from urllib.parse import urlparse


EXPRESSIONS = (
    # placeholder
    "lorem ipsum", 
    # broken pages
    "javascript is disabled", "enable javascript", "javascript must be enabled",
    # spam
    "click here to", "buy now", "free shipping", "limited time offer", "casino",
    "work from home", "earn money online",
)

# matched anywhere in the hostname
DOMAIN_KEYWORDS = ("math", "physics", "python", "tutorial", "learn", "edu", "wiki")
# matched as the domain or a parent domain (only sites the keywords miss)
DOMAINS = (
    # academic / encyclopedic
    ".ac.uk", ".ac.jp", "britannica.com", "scholarpedia.org", "nih.gov", "nasa.gov",
    "plato.stanford.edu", "openstax.org", "libretexts.org",
    # math
    "khanacademy.org", "brilliant.org", "artofproblemsolving.com", "cut-the-knot.org",
    "socratic.org", "byjus.com", "cuemath.com",
    # programming
    "stackoverflow.com", "stackexchange.com", "geeksforgeeks.org", "w3schools.com",
    "programiz.com", "freecodecamp.org", "developer.mozilla.org", "javatpoint.com",
    "baeldung.com", "digitalocean.com",
    # science
    "phys.org", "sciencedaily.com", "towardsdatascience.com",
)


def document_quality(document, _record):
    words = document.split()
    if not 50 <= len(words) <= 100_000: return False                                            # keep documents with 50-100k words
    if not 3 <= sum(map(len, words)) / len(words) <= 10: return False                           # keep documents with average word length 3-10
    
    lines = [l.strip() for l in document.splitlines() if l.strip()]
    if sum(l[0] in "•-*" for l in lines) / len(lines) > 0.9: return False                       # keep documents where at most 90% of lines start with a bullet
    if sum(l.endswith(("...", "…")) for l in lines) / len(lines) > 0.3: return False            # keep documents where at most 30% of lines end with an ellipsis
    if Counter(lines).most_common(1)[0][1] / len(lines) > 0.3: return False                     # keep documents where the most common line appears at most 30% of the time
    
    low = document.lower()
    return not any(b in low for b in EXPRESSIONS)

def source_quality(_document, record):
    if record["language_score"] < 0.9: return False                                             # keep documents with confident english

    host = urlparse(record["url"]).netloc.lower()                                               # keep documents from reliable sources
    return (any(host.endswith(d) or f".{d}" in host for d in DOMAINS)
            or any(k in host for k in DOMAIN_KEYWORDS))

def quality(document, record):
    return document_quality(document, record) and source_quality(document, record)
    