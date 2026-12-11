import json
import sys
from pathlib import Path

R = Path(__file__).parent / "results"


def rank_of(ranked, pid):
    return ranked.index(pid) + 1 if pid in ranked else None


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "agent_groq_r1.json"
    agent = [r for r in json.loads(path.read_text())["cases"] if not r.get("error")]
    base = {r["case_id"]: r for r in json.loads((R / "baseline_bm25.json").read_text())["cases"]}

    print(f"{'case':16s} {'BM25':>5s} {'agent':>6s} {'judged?':>8s} {'gold':>5s} {'best':>5s}  verdict")
    counts = {}
    for r in agent:
        b = base[r["case_id"]]["ranked"]
        judged = r.get("judged", {})
        for g in r["gold"]:
            br, ar = rank_of(b, g), rank_of(r["ranked"], g)
            gs = judged.get(g, {}).get("score")
            best = max((j["score"] for j in judged.values()), default=None)
            if g not in judged:
                verdict = "SEARCH MISS"
            elif ar and ar <= 10:
                verdict = "ok" if not br or ar <= br else "ok (worse than BM25)"
            else:
                verdict = "JUDGE MISS"
            if br and br <= 10 and (not ar or ar > 10):
                verdict += "  <-- BM25 had it, agent lost it"
            counts[verdict.split("  ")[0]] = counts.get(verdict.split("  ")[0], 0) + 1
            print(f"{r['case_id']:16s} {br or '-':>5} {ar or '-':>6} {'yes' if g in judged else 'no':>8s} "
                  f"{gs if gs is not None else '-':>5} {best if best is not None else '-':>5}  {verdict}")
    print("\nSummary (one count per examiner patent):")
    for k, v in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {k:24s} {v}")


if __name__ == "__main__":
    main()
