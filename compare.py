import argparse
import json
from pathlib import Path

from search import summarise

R = Path(__file__).parent / "results"
V1 = R / "agent_groq_r1.json"
V2 = R / "agent_groq_v2_r1.json"
OUT = {"main": "comparison.md", "all": "comparison_v2_all.md", "new": "comparison_v2_new.md"}


def load(path):
    rows = json.loads(Path(path).read_text())["cases"]
    return {r["case_id"]: r for r in rows if not r.get("error")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["main", "all", "new"], default="main")
    args = ap.parse_args()

    systems = {"BM25": load(R / "baseline_bm25.json")}
    if args.set == "main":
        systems["Agent v1"] = load(V1)
    systems["Agent v2"] = load(V2)

    common = set.intersection(*(set(s) for s in systems.values()))
    if args.set == "new":
        seen = {r["case_id"] for r in json.loads(V1.read_text())["cases"]}
        common -= seen

    print(f"Comparing on {len(common)} cases ({args.set}).\n")
    metrics = {}
    for name, rows in systems.items():
        m = summarise([(rows[c]["ranked"], rows[c]["gold"]) for c in sorted(common)])
        sec = [rows[c].get("seconds", 0) for c in common]
        tok = [rows[c]["tokens"] for c in common if rows[c].get("tokens")]
        m["sec/case"] = round(sum(sec) / len(sec), 1) if name != "BM25" else 0
        m["tokens/case"] = round(sum(tok) / len(tok)) if tok else ("0" if name == "BM25" else "n/a")
        metrics[name] = m

    keys = ["hit@5", "recall@5", "hit@10", "recall@10", "recall@20", "MRR", "sec/case", "tokens/case"]
    names = list(metrics)
    lines = ["| metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(metrics[n].get(k, "-")) for n in names) + " |")
    table = "\n".join(lines)
    print(table)
    (R / OUT[args.set]).write_text(f"Cases: {len(common)} ({args.set})\n\n{table}\n")
    print(f"\nSaved -> results/{OUT[args.set]}")


if __name__ == "__main__":
    main()
