import argparse
import json
import re

from prepare_data import DATA, as_obj, as_text, load_parquet

REF = re.compile(r"\bclaims?\s+(\d+)", re.I)
MARKER = re.compile(r"\[Claim\s+(\d+)\]")


def claim_number_of(text):
    """'10. [Claim 10] The ...' -> 10"""
    m = re.match(r"\s*(\d+)\s*\.", text) or re.search(r"\[Claim\s+(\d+)\]", text)
    return int(m.group(1)) if m else None


def strip_header(text):
    return re.sub(r"^\s*\d+\s*\.\s*(\[Claim\s+\d+\]\s*)?", "", text)


def parent_of(text):
    """First claim number this claim refers to, or None if it is an independent claim.
    '[Claim N]' markers are labels, not references, so they are removed first."""
    m = REF.search(MARKER.sub(" ", strip_header(text)))
    return int(m.group(1)) if m else None


def split_claims(claims):
    """{claim number: text}. In PANORAMA one list item can hold MANY claims in a row
    ('1. [Claim 1] An apparatus ... [Claim 2] The apparatus of claim 1 ...'), so we join
    everything and split on the [Claim N] markers."""
    texts = [as_text(c) for c in claims]
    full = " ".join(texts)
    parts = MARKER.split(full)
    by_num = {}
    if len(parts) > 1:
        for i in range(1, len(parts), 2):
            t = re.sub(r"\s*\d+\s*\.\s*$", "", parts[i + 1]).strip()   
            if t:
                by_num.setdefault(int(parts[i]), t)
    else:                                       
        for i, t in enumerate(texts):
            by_num[claim_number_of(t) or i + 1] = t
    return by_num


def claim_chain(claims, number, max_depth=10):
    """Return the parent claims of claim `number`, main (independent) claim first."""
    by_num = split_claims(claims)
    chain, seen = [], {number}
    cur = by_num.get(number)
    for _ in range(max_depth):
        if not cur:
            break
        p = parent_of(cur)
        if p is None or p in seen or p not in by_num:
            break
        seen.add(p)
        cur = by_num[p]
        chain.append(strip_header(cur))
    return list(reversed(chain))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", default=None)
    args = ap.parse_args()

    df = load_parquet(args.parquet)
    claims_by_case = {}
    for _, row in df.iterrows():
        ctx = as_obj(row["context"]) or {}
        claims = as_obj(ctx.get("claims"))
        if isinstance(claims, list):
            claims_by_case[f'{row["application_number"]}_c{row["claim_number"]}'] = (
                claims, int(row["claim_number"]))

    path = DATA / "test_cases.json"
    cases = json.loads(path.read_text())
    n_dep = 0
    for c in cases:
        claims, num = claims_by_case.get(c["case_id"], ([], c["claim_number"]))
        chain = claim_chain(claims, num)
        c["parent_claims"] = "\n".join(chain)
        c["is_dependent"] = bool(chain) or parent_of(c["claim"]) is not None
        n_dep += c["is_dependent"]
    path.write_text(json.dumps(cases, indent=1))
    print(f"{n_dep} of {len(cases)} test cases are dependent claims "
          f"({sum(1 for c in cases if c['parent_claims'])} got parent claims added)")
    ex = next((c for c in cases if c["parent_claims"]), None)
    if ex:
        print(f"\nExample {ex['case_id']}:\n  claim : {ex['claim'][:150]}\n  parent: {ex['parent_claims'][:150]}")


if __name__ == "__main__":
    main()
