Ablation on 22 cases (no LLM calls; uses saved queries and judge scores)

| system | hit@5 | recall@5 | hit@10 | recall@10 | recall@20 | MRR |
|---|---|---|---|---|---|---|
| BM25 (no LLM) | 0.591 | 0.568 | 0.818 | 0.720 | 0.735 | 0.518 |
| Queries only, v1 style (raw x1, no judge) | 0.636 | 0.553 | 0.818 | 0.712 | 0.735 | 0.497 |
| Queries only, v2 style (raw x3, no judge) | 0.682 | 0.583 | 0.818 | 0.735 | 0.750 | 0.565 |
| v2 queries + judge, judge weight 1.0 | 0.773 | 0.689 | 0.818 | 0.735 | 0.750 | 0.581 |
| v2 queries + judge, judge weight 0.8 | 0.773 | 0.689 | 0.818 | 0.735 | 0.750 | 0.581 |
| v2 queries + judge, judge weight 0.6 | 0.773 | 0.689 | 0.818 | 0.735 | 0.750 | 0.625 |
| v2 queries + judge, judge weight 0.4 | 0.773 | 0.689 | 0.818 | 0.735 | 0.750 | 0.603 |
| v2 queries + judge, judge weight 0.2 | 0.773 | 0.689 | 0.818 | 0.735 | 0.750 | 0.618 |
| Agent v2 as actually run | 0.773 | 0.689 | 0.818 | 0.735 | 0.750 | 0.623 |
