import argparse
import json
import os
import time
from pathlib import Path

from agent import build_agent, run_case
from llm import TOKENS, DailyLimitError
from search import DATA, PatentSearch, summarise

RESULTS = Path(__file__).parent / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--version", type=int, default=1, help="agent version (1 or 2)")
    args = ap.parse_args()

    provider = os.getenv("LLM_PROVIDER", "ollama")

    tag = args.tag or (f"{provider}_r{args.rounds}" if args.version == 1
                       else f"{provider}_v{args.version}_r{args.rounds}")
    out_path = RESULTS / f"agent_{tag}.json"
    RESULTS.mkdir(exist_ok=True)

    cases = json.loads((DATA / "test_cases.json").read_text())[: args.limit]
    engine = PatentSearch.from_disk()
    agent = build_agent(engine, version=args.version)
    print(f"Agent v{args.version} -> results/agent_{tag}.json")

    done = {}
    if out_path.exists():
        done = {r["case_id"]: r for r in json.loads(out_path.read_text())["cases"] if not r.get("error")}
        print(f"Resuming: {len(done)} cases already done")

    for i, c in enumerate(cases, 1):
        if c["case_id"] in done:
            continue
        t0 = time.time()
        tok0, calls0 = TOKENS["total"], TOKENS["calls"]
        try:
            out = run_case(agent, c, max_rounds=args.rounds, write_report=False)
            row = {
                "case_id": c["case_id"], "gold": c["gold"], "ranked": out["ranked"][:50],
                "features": out["features"], "queries": out["queries"], "rounds": out["round"],
                "judged": out["judged"], "version": args.version,
                "tokens": TOKENS["total"] - tok0, "llm_calls": TOKENS["calls"] - calls0,
                "seconds": round(time.time() - t0, 1), "error": None,
            }
        except DailyLimitError as e:                
            print(f"\nSTOPPED: {e}")
            break
        except Exception as e:                        
            row = {"case_id": c["case_id"], "gold": c["gold"], "ranked": [],
                   "seconds": round(time.time() - t0, 1), "error": repr(e)}
        done[c["case_id"]] = row
        hit = bool(set(row["ranked"][:10]) & set(c["gold"]))
        print(f"[{i}/{len(cases)}] {c['case_id']}  {row['seconds']}s  "
              f"{'HIT@10' if hit else 'miss'}{'  ERROR ' + row['error'] if row['error'] else ''}")
        rows = [done[x["case_id"]] for x in cases if x["case_id"] in done]
        out_path.write_text(json.dumps({"metrics": summarise([(r["ranked"], r["gold"]) for r in rows]),
                                        "cases": rows}, indent=1))

    rows = [done[x["case_id"]] for x in cases if x["case_id"] in done]
    ok = [r for r in rows if not r.get("error")]         
    ok_ids = {r["case_id"] for r in ok}
    agent_m = summarise([(r["ranked"], r["gold"]) for r in ok])

    base_path = RESULTS / "baseline_bm25.json"
    base_m = None
    if base_path.exists():
        base = {r["case_id"]: r for r in json.loads(base_path.read_text())["cases"]}
        base_m = summarise([(base[x["case_id"]]["ranked"], x["gold"]) for x in cases
                            if x["case_id"] in base and x["case_id"] in ok_ids])

    print(f"\n{'metric':10s} {'BM25':>8s} {'agent v' + str(args.version):>9s}")
    for k, v in agent_m.items():
        print(f"{k:10s} {str(base_m.get(k, '-')) if base_m else '-':>8s} {v:>9}")
    errors = sum(1 for r in rows if r.get("error"))
    if errors:
        print(f"\n{errors} case(s) crashed and are left out of BOTH columns. Run again to redo them.")
    print(f"\nErrors: {errors}   Avg seconds/case: {sum(r['seconds'] for r in rows) / max(1, len(rows)):.1f}")
    with_tok = [r for r in ok if r.get("tokens")]
    if with_tok:
        print(f"Avg tokens/case: {sum(r['tokens'] for r in with_tok) / len(with_tok):.0f}   "
              f"Avg LLM calls/case: {sum(r['llm_calls'] for r in with_tok) / len(with_tok):.1f}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
