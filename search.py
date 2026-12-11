import json
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

DATA = Path(__file__).parent / "data"

STOP = set("""
a an the and or of to in on for with by from at as is are be been being this that these those
it its into than then so such which wherein whereby said claim claims comprising comprises comprise
including includes having has have least one plurality first second third configured
device system method apparatus means further each based least portion
""".split())


def tokenize(text: str):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP and len(w) > 1]


def doc_text(p: dict) -> str:
    return f'{p["title"]} {p["title"]} {p["abstract"]} {p["claims"]}'


class PatentSearch:
    def __init__(self, pool):
        self.pool = pool
        self.by_id = {p["patent_id"]: p for p in pool}
        self.ids = [p["patent_id"] for p in pool]
        self.bm25 = BM25Okapi([tokenize(doc_text(p)) for p in pool])

    @classmethod
    def from_disk(cls):
        return cls(json.loads((DATA / "pool.json").read_text()))

    def search(self, query: str, k: int = 10):
        """Return [(patent_id, score), ...] best first."""
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.ids[i], float(scores[i])) for i in top]


def recall_at_k(ranked, gold, k):
    if not gold:
        return 0.0
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def hit_at_k(ranked, gold, k):
    return 1.0 if set(ranked[:k]) & set(gold) else 0.0


def mrr(ranked, gold):
    for i, pid in enumerate(ranked, 1):
        if pid in gold:
            return 1.0 / i
    return 0.0


def summarise(per_case, ks=(5, 10, 20)):
    """percase: list of (ranked_ids, gold_ids), Returns a dict of averages"""
    n = max(1, len(per_case))
    out = {"n_cases": len(per_case)}
    for k in ks:
        out[f"recall@{k}"] = round(sum(recall_at_k(r, g, k) for r, g in per_case) / n, 3)
        out[f"hit@{k}"] = round(sum(hit_at_k(r, g, k) for r, g in per_case) / n, 3)
    out["MRR"] = round(sum(mrr(r, g) for r, g in per_case) / n, 3)
    return out
