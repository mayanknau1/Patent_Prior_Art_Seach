import json
from pathlib import Path

from search import DATA, PatentSearch, summarise

R = Path(__file__).parent / "results"


def fuse(engine, case, queries, raw_w):
    raw = f'{case["title"]} {case["abstract"]} {case["claim"]}'
    fused = {}
    for q, w in [(raw, raw_w)] + [(q, 1) for q in queries]:
        for r, (pid, _) in enumerate(engine.search(q, k=30), 1):
            fused[pid] = fused.get(pid, 0.0) + w / (60 + r)
    return fused


def blend(fused, judged, w):
    top = max(fused.values())
    ranked = sorted(judged, key=lambda p: -(w * judged[p]["score"] / 10 + (1 - w) * fused.get(p, 0) / top))
    return ranked + [p for p in sorted(fused, key=lambda p: -fused[p]) if p not in judged]


def load(name):
    return {r["case_id"]: r for r in json.loads((R / name).read_text())["cases"] if not r.get("error")}


def main():
    engine = PatentSearch.from_disk()
    cases = {c["case_id"]: c for c in json.loads((DATA / "test_cases.json").read_text())}
    base, v1, v2 = load("baseline_bm25.json"), load("agent_groq_r1.json"), load("agent_groq_v2_r1.json")
    ids = [c for c in v2 if c in v1 and c in base]

    systems = {}
    for cid in ids:
        c = cases[cid]
        f1 = fuse(engine, c, v1[cid]["queries"], 1)
        f3 = fuse(engine, c, v2[cid]["queries"], 3)
        systems.setdefault("BM25 (no LLM)", []).append(base[cid]["ranked"])
        systems.setdefault("Queries only, v1 style (raw x1, no judge)", []).append(sorted(f1, key=lambda p: -f1[p]))
        systems.setdefault("Queries only, v2 style (raw x3, no judge)", []).append(sorted(f3, key=lambda p: -f3[p]))
        for w in (1.0, 0.8, 0.6, 0.4, 0.2):
            systems.setdefault(f"v2 queries + judge, judge weight {w}", []).append(blend(f3, v2[cid]["judged"], w))
        systems.setdefault("Agent v2 as actually run", []).append(v2[cid]["ranked"])

    keys = ["hit@5", "recall@5", "hit@10", "recall@10", "recall@20", "MRR"]
    lines = [f"Ablation on {len(ids)} cases (no LLM calls; uses saved queries and judge scores)\n",
             "| system | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for name, ranked in systems.items():
        m = summarise([(r, cases[cid]["gold"]) for r, cid in zip(ranked, ids)])
        lines.append(f"| {name} | " + " | ".join(f"{m[k]:.3f}" for k in keys) + " |")
    out = "\n".join(lines)
    print(out)
    (R / "ablation.md").write_text(out + "\n")
    print("\nSaved -> results/ablation.md")


if __name__ == "__main__":
    main()
