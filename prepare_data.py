import argparse
import json
import random
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"


def as_obj(x):
    if x is None:
        return None
    if isinstance(x, str):
        s = x.strip()
        if s[:1] in "[{":
            try:
                return json.loads(s)
            except json.JSONDecodeError:
                return x
        return x
    if hasattr(x, "tolist"):         
        return x.tolist()
    return x


def as_text(x):
    x = as_obj(x)
    if x is None:
        return ""
    if isinstance(x, list):
        return "\n".join(as_text(i) for i in x)
    if isinstance(x, dict):
        return "\n".join(as_text(v) for v in x.values())
    return str(x)


def pick_claim(claims, claim_number):
    claims = as_obj(claims)
    if isinstance(claims, list) and claims:
        try:
            i = int(claim_number) - 1
            if 0 <= i < len(claims):
                return as_text(claims[i])
        except (TypeError, ValueError):
            pass
        return as_text(claims[0])
    return as_text(claims)


def load_parquet(path=None):
    if path is None:
        from huggingface_hub import hf_hub_download
        path = hf_hub_download(
            repo_id="LG-AI-Research/PANORAMA",
            filename="PAR4PC/test.parquet",
            repo_type="dataset",
        )
    print(f"Reading {path}")
    return pd.read_parquet(path)


def row_to_case(row):
    ctx = as_obj(row["context"]) or {}
    options = as_obj(row["options"]) or {}
    letters_gold = [str(a) for a in (as_obj(row.get("gold_answers")) or [])]
    letters_silver = [str(a) for a in (as_obj(row.get("silver_answers")) or [])]

    candidates = {}
    for letter, opt in options.items():
        opt = as_obj(opt)
        if not opt:
            continue
        pid = str(opt.get("patent_id") or "").strip()
        if not pid:
            continue
        candidates[letter] = {
            "patent_id": pid,
            "title": as_text(opt.get("title")),
            "abstract": as_text(opt.get("abstract")),
            "claims": as_text(opt.get("claims"))[:4000],   
        }

    gold = [candidates[l]["patent_id"] for l in letters_gold if l in candidates]
    silver = [candidates[l]["patent_id"] for l in letters_silver if l in candidates]

    case = {
        "case_id": f'{row["application_number"]}_c{row["claim_number"]}',
        "application_number": str(row["application_number"]),
        "claim_number": int(row["claim_number"]),
        "title": as_text(ctx.get("title")),
        "abstract": as_text(ctx.get("abstract")),
        "claim": pick_claim(ctx.get("claims"), row["claim_number"]),
        "gold": gold,
        "silver": silver,
    }
    return case, list(candidates.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None, help="local path to PAR4PC/test.parquet")
    ap.add_argument("--n", type=int, default=50, help="number of test cases")
    ap.add_argument("--pool-rows", type=int, default=500,
                    help="rows whose candidates go into the search pool (more = harder)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = load_parquet(args.parquet)
    print(f"Rows: {len(df)}  Columns: {list(df.columns)}")

    cases, pool = [], {}
    skipped = 0
    for _, row in df.iterrows():
        case, cands = row_to_case(row)
        for c in cands:
            pool.setdefault(c["patent_id"], c)
        case["candidates"] = [c["patent_id"] for c in cands]
        if case["gold"] and case["claim"]:
            cases.append(case)
        else:
            skipped += 1          
    print(f"Usable cases: {len(cases)}  (skipped {skipped} with no patent gold answer)")

    random.seed(args.seed)
    random.shuffle(cases)
    seen, test = set(), []
    for c in cases:
        if c["application_number"] in seen:
            continue
        seen.add(c["application_number"])
        test.append(c)
        if len(test) == args.n:
            break

    needed = set()
    for c in test:
        needed.update(c["candidates"])
    extra_ids = list(pool.keys())
    random.shuffle(extra_ids)
    target = max(len(needed), args.pool_rows * 8)
    pool_ids = list(needed) + [p for p in extra_ids if p not in needed]
    pool_ids = pool_ids[:target]
    final_pool = [pool[p] for p in pool_ids]

    DATA.mkdir(exist_ok=True)
    (DATA / "test_cases.json").write_text(json.dumps(test, indent=1))
    (DATA / "pool.json").write_text(json.dumps(final_pool))
    print(f"Saved {len(test)} test cases -> data/test_cases.json")
    print(f"Saved {len(final_pool)} patents in search pool -> data/pool.json")
    avg_gold = sum(len(c["gold"]) for c in test) / max(1, len(test))
    print(f"Average gold patents per case: {avg_gold:.2f}")


if __name__ == "__main__":
    main()
