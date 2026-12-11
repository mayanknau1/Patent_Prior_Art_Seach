import json
from pathlib import Path

from search import DATA, PatentSearch, summarise

RESULTS = Path(__file__).parent / "results"


def main():
    cases = json.loads((DATA / "test_cases.json").read_text())
    engine = PatentSearch.from_disk()
    print(f"{len(cases)} test cases, {len(engine.pool)} patents in pool")

    rows, per_case = [], []
    for c in cases:
        query = f'{c["title"]} {c["abstract"]} {c["claim"]}'
        ranked = [pid for pid, _ in engine.search(query, k=20)]
        per_case.append((ranked, c["gold"]))
        rows.append({"case_id": c["case_id"], "gold": c["gold"], "ranked": ranked})

    metrics = summarise(per_case)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "baseline_bm25.json").write_text(json.dumps({"metrics": metrics, "cases": rows}, indent=1))
    print("BM25 baseline:")
    for k, v in metrics.items():
        print(f"  {k:10s} {v}")
    print("Saved -> results/baseline_bm25.json")


if __name__ == "__main__":
    main()
