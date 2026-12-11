import argparse
import json
from typing import TypedDict

from langgraph.graph import END, StateGraph

from llm import ask, ask_json, get_llm
from search import DATA, PatentSearch

CONFIGS = {
    1: dict(n_per_query=30, n_judge=15, batch=5, abstract_chars=600, claim_chars=400,
            raw_weight=1, force_bm25_top=0, use_chain=False, judge_weight=1.0, judge_prompt=1),
    2: dict(n_per_query=30, n_judge=10, batch=6, abstract_chars=400, claim_chars=300,
            raw_weight=3, force_bm25_top=5, use_chain=True, judge_weight=0.6, judge_prompt=2),
}
GOOD_SCORE = 6       


class State(TypedDict, total=False):
    case: dict            
    features: dict      
    queries: list          
    fused: dict            
    judged: dict        
    round: int
    max_rounds: int
    write_report: bool
    ranked: list         
    report: str


JUDGE_PROMPT_V1 = (
    "JUDGE as a patent examiner. For each older patent below, score 0-10 how much it "
    "discloses the same features as the new invention's claim "
    "(10 = same invention, 5 = shares some key features, 0 = unrelated)."
)
JUDGE_PROMPT_V2 = (
    "JUDGE as a patent examiner doing a prior-art search. Examiners cite an older patent when it "
    "discloses ANY important feature of the claim, even if it does not show everything "
    "(several patents are often combined). For each older patent below, score 0-10:\n"
    "  9-10 = discloses all features of the claim\n"
    "  6-8  = discloses the main feature(s), or the specific added detail of the claim\n"
    "  3-5  = same kind of device/method with some shared features\n"
    "  1-2  = same general technical field only\n"
    "  0    = unrelated"
)


def build_agent(engine: PatentSearch, llm=None, version: int = 2):
    llm = llm or get_llm()
    cfg = CONFIGS[version]

    def invention_text(case, limit=2500):
        if cfg["use_chain"] and case.get("parent_claims"):
            text = (f'Title: {case["title"]}\nAbstract: {case["abstract"][:500]}\n'
                    f'Parent claim(s) it depends on: {case["parent_claims"][:1000]}\n'
                    f'Claim being examined: {case["claim"][:800]}')
            return text[:limit + 600]
        return f'Title: {case["title"]}\nAbstract: {case["abstract"]}\nClaim: {case["claim"]}'[:limit]

    def understand(state: State):
        prompt = (
            "You are a patent examiner. Read this invention and list its key technical FEATURES "
            "(the parts and steps that make it work) and the problem it solves.\n\n"
            f"{invention_text(state['case'])}\n\n"
            'Format: {"problem": "...", "features": ["...", "..."]} (3 to 6 features)'
        )
        features = ask_json(llm, prompt, {"problem": "", "features": []})
        return {"features": features, "round": 1, "queries": [], "fused": {}, "judged": {}}

    def make_queries(state: State):
        f = state["features"]
        retry_note = ""
        if state.get("round", 1) > 1:
            retry_note = ("\nThe previous queries found nothing close. Earlier queries: "
                          f"{state['queries']}\nUse DIFFERENT words: synonyms, broader terms, "
                          "or how an older patent would describe the same idea.\n")
        prompt = (
            "Write 4 keyword search QUERIES to find older patents that describe the same idea. "
            "Each query 4-10 words. Use different wording in each one: technical synonyms, "
            "the function, and the main components. No boolean operators.\n\n"
            f"Problem: {f.get('problem', '')}\nFeatures: {f.get('features', [])}\n"
            f"{invention_text(state['case'], 1200)}\n{retry_note}\n"
            'Format: {"queries": ["...", "...", "...", "..."]}'
        )
        out = ask_json(llm, prompt, {"queries": []})
        new = [q for q in out.get("queries", []) if isinstance(q, str) and q.strip()][:6]
        return {"queries": state.get("queries", []) + new}

    def raw_query(case):
        return f'{case["title"]} {case["abstract"]} {case["claim"]}'

    def search(state: State):
        queries = [(raw_query(state["case"]), cfg["raw_weight"])] + [(q, 1) for q in state["queries"]]
        fused = {}
        for q, w in queries:
            for rank, (pid, _) in enumerate(engine.search(q, k=cfg["n_per_query"]), 1):
                fused[pid] = fused.get(pid, 0.0) + w / (60 + rank)   # Reciprocal Rank Fusion
        return {"fused": fused}

    def judge(state: State):
        judged = dict(state.get("judged", {}))
        order = sorted(state["fused"], key=lambda p: -state["fused"][p])
        todo = [p for p in order if p not in judged][:cfg["n_judge"]]
        if cfg["force_bm25_top"]:                     
            for pid, _ in engine.search(raw_query(state["case"]), k=cfg["force_bm25_top"]):
                if pid not in judged and pid not in todo:
                    todo.append(pid)
        header = JUDGE_PROMPT_V2 if cfg["judge_prompt"] == 2 else JUDGE_PROMPT_V1
        b = cfg["batch"]
        for i in range(0, len(todo), b):
            batch = todo[i:i + b]
            labels = {f"P{j + 1}": pid for j, pid in enumerate(batch)}
            docs = "\n\n".join(
                f"[{lab}] {engine.by_id[pid]['title']}\n"
                f"{engine.by_id[pid]['abstract'][:cfg['abstract_chars']]}\n"
                f"First claim: {engine.by_id[pid]['claims'][:cfg['claim_chars']]}"
                for lab, pid in labels.items()
            )
            prompt = (
                f"{header}\n\n"
                f"NEW INVENTION\n{invention_text(state['case'], 1500)}\n\n"
                f"OLDER PATENTS\n{docs}\n\n"
                'Format: {"scores": [{"id": "P1", "score": 7, "reason": "one short sentence"}, ...]}'
            )
            out = ask_json(llm, prompt, {"scores": []})
            for s in out.get("scores", []):
                pid = labels.get(str(s.get("id", "")).strip("[] "))
                if pid:
                    try:
                        score = float(s.get("score", 0))
                    except (TypeError, ValueError):
                        score = 0.0
                    judged[pid] = {"score": score, "reason": str(s.get("reason", ""))}
            for pid in batch:                      
                judged.setdefault(pid, {"score": 0.0, "reason": "not scored by model"})
        return {"judged": judged}

    def should_retry(state: State):
        best = max((j["score"] for j in state["judged"].values()), default=0)
        if best < GOOD_SCORE and state.get("round", 1) < state.get("max_rounds", 1):
            return "retry"
        return "done"

    def next_round(state: State):
        return {"round": state.get("round", 1) + 1}

    def rank(state: State):
        fused, judged = state["fused"], state["judged"]
        w = cfg["judge_weight"]
        if w >= 1.0:         
            by_judge = sorted(judged, key=lambda p: (-judged[p]["score"], -fused.get(p, 0)))
        else:                
            top = max(fused.values(), default=1.0) or 1.0

            def final(p):
                return w * judged[p]["score"] / 10 + (1 - w) * fused.get(p, 0) / top
            for p in judged:
                judged[p]["final"] = round(final(p), 3)
            by_judge = sorted(judged, key=lambda p: -final(p))
        rest = [p for p in sorted(fused, key=lambda p: -fused[p]) if p not in judged]
        return {"ranked": by_judge + rest, "judged": judged}

    def report(state: State):
        if not state.get("write_report", True):
            return {"report": ""}
        top = state["ranked"][:5]
        lines = "\n".join(
            f"- {pid}: {engine.by_id[pid]['title']} (score {state['judged'].get(pid, {}).get('score', '-')}): "
            f"{state['judged'].get(pid, {}).get('reason', '')}" for pid in top
        )
        prompt = (
            "Write a short prior-art report (max 150 words) for the inventor, in plain language. "
            "Say which older patents are closest, what they share with the invention, and what may "
            "still be new.\n\n"
            f"{invention_text(state['case'], 1200)}\n\nClosest patents found:\n{lines}"
        )
        return {"report": ask(llm, prompt)}

    g = StateGraph(State)
    for name, fn in [("understand", understand), ("make_queries", make_queries), ("search", search),
                     ("judge", judge), ("next_round", next_round), ("rank", rank), ("report", report)]:
        g.add_node(name, fn)
    g.set_entry_point("understand")
    g.add_edge("understand", "make_queries")
    g.add_edge("make_queries", "search")
    g.add_edge("search", "judge")
    g.add_conditional_edges("judge", should_retry, {"retry": "next_round", "done": "rank"})
    g.add_edge("next_round", "make_queries")
    g.add_edge("rank", "report")
    g.add_edge("report", END)
    return g.compile()


def run_case(agent, case, max_rounds=1, write_report=True):
    return agent.invoke({"case": case, "max_rounds": max_rounds, "write_report": write_report})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("idx", nargs="?", type=int, default=0)
    ap.add_argument("--version", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=1)
    args = ap.parse_args()

    cases = json.loads((DATA / "test_cases.json").read_text())
    engine = PatentSearch.from_disk()
    agent = build_agent(engine, version=args.version)
    case = cases[args.idx]
    print(f"Agent v{args.version}. Invention: {case['title']}  ({case['case_id']})\n")
    if case.get("parent_claims"):
        print(f"Parent claims: {case['parent_claims'][:200]}...\n")
    out = run_case(agent, case, max_rounds=args.rounds)
    print("Features:", out["features"])
    print("Queries:", out["queries"])
    print("\nTop 10:")
    for pid in out["ranked"][:10]:
        mark = "  <-- examiner cited" if pid in case["gold"] else ""
        j = out["judged"].get(pid, {})
        print(f"  {pid}  score={j.get('score', '-')}  final={j.get('final', '-')}  "
              f"{engine.by_id[pid]['title'][:55]}{mark}")
    print("\nReport:\n", out["report"])
