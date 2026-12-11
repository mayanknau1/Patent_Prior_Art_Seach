# "Patent Prior Art Search Agent" using LangGraph

  LLM agent built with LangGraph that searches for patent prior art. 
  Given a patent claim, it extracts key features, writes its own search queries, 
  and uses an LLM judge to rank results. On the PANORAMA dataset it finds 
  an examiner cited patent (gold) in the top 5 for 77% of claims (using LLM), vs 59% for BM25 (Raw Text).

## Files

**File and what it does**

  prepare_data.py: Downloads PANORAMA PAR4PC test file (12 MB) and builds `data/test_cases.json` and `data/pool.json` 
  search.py: BM25 keyword search + metrics (recall@k, hit@k, MRR) 
  baseline.py: Plain BM25, no LLM. The number to beat 
  llm.py: Picks the LLM (Ollama / Groq / OpenAI / mock), In this project i choose Groq
  agent.py: The LangGraph agent 
  evaluate.py: Runs the agent on all cases, compares it with the baseline 
  tests/make_fake_parquet.py: Fake mini-dataset, only to check the code runs 


# 1. data (downloads 12 MB from Hugging Face)
  python prepare_data.py --n 50 --pool-rows 500

# 2. baseline
  python baseline.py (this is the baseline for the project)

# 3. pick an LLM, then test the agent on one case
  Option B, free API key from console.groq.com (faster, bigger model):
  export LLM_PROVIDER=groq GROQ_API_KEY=...
  python agent.py 0

# 4. evaluation: first 5 cases, then all
  python evaluate.py --limit 5
  python evaluate.py

Test the code without any model: `LLM_PROVIDER=mock python agent.py 0`

## The graph

  ```
  understand -> make_queries -> search -> judge --(nothing good & rounds left)--> next_round -> make_queries
                                             \--(done)--> rank -> report -> END
  ```

  1. Search: runs BM25 for the raw invention text plus every LLM query, merged with Reciprocal Rank Fusion
  2. Judge: reads the top 15 candidates in batches of 5 and scores each 0–10
  3. `--rounds 2` turns on the retry loop (Day 2 experiment)

## Agent v2 (Next Day, becuase same day limits was reached)

  v2 fixes what diagnose.py found in v1: parent claims for dependent claims, a judge prompt that
  scores partial overlap, BM25 top 5 always judged, raw invention text weighted 3x in the
  fusion, and final rank = 60% judge + 40% search score`

  ```
  python3 add_claim_chain.py                       # once: adds parent claims to the test cases
  python3 agent.py 1                               # v2 on one case, check it looks right
  python3 evaluate.py --version 2 --limit 22       # same 22 cases as v1
  python3 compare.py                               # BM25 vs v1 vs v2 table -> results/comparison.md
  python3 diagnose.py results/agent_groq_v2_r1.json > diagnose_v2.txt
  ```
