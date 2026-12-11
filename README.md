# Patent prior-art search agent (LangGraph)

You describe an invention. The agent searches a collection of patents and returns the ones
closest to it. We score it against the patents that real USPTO examiners cited
(PANORAMA dataset, PAR4PC task).

## Files

| File | What it does |
|---|---|
| `prepare_data.py` | Downloads PANORAMA PAR4PC test file (~12 MB) and builds `data/test_cases.json` + `data/pool.json` |
| `search.py` | BM25 keyword search + metrics (recall@k, hit@k, MRR) |
| `baseline.py` | Plain BM25, no LLM. The number to beat |
| `llm.py` | Picks the LLM (Ollama / Groq / OpenAI / mock) |
| `agent.py` | The LangGraph agent |
| `evaluate.py` | Runs the agent on all cases, compares it with the baseline |
| `tests/make_fake_parquet.py` | Fake mini-dataset, only to check the code runs |

## Run it on your Mac

```bash
cd patent-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. data (downloads ~12 MB from Hugging Face)
python prepare_data.py --n 50 --pool-rows 500

# 2. baseline
python baseline.py

# 3. pick an LLM, then test the agent on one case
#    Option A, free and local:  brew install ollama && ollama serve   (in another terminal)
#                               ollama pull llama3.1:8b
export LLM_PROVIDER=ollama
#    Option B, free API key from console.groq.com (faster, bigger model):
# export LLM_PROVIDER=groq GROQ_API_KEY=...
python agent.py 0

# 4. evaluation: first 5 cases, then all
python evaluate.py --limit 5
python evaluate.py
```

Test the code without any model: `LLM_PROVIDER=mock python agent.py 0`

## The graph

```
understand -> make_queries -> search -> judge --(nothing good & rounds left)--> next_round -> make_queries
                                           \--(done)--> rank -> report -> END
```

- **search** runs BM25 for the raw invention text plus every LLM query, merged with Reciprocal Rank Fusion
- **judge** reads the top 15 candidates in batches of 5 and scores each 0–10
- `--rounds 2` turns on the retry loop (Day 2 experiment)

## Agent v2 (Day 2)

v2 fixes what `diagnose.py` found in v1: parent claims for dependent claims, a judge prompt that
scores partial overlap, BM25's top 5 always judged, raw invention text weighted 3x in the
fusion, and final rank = 60% judge + 40% search score. v1 is still runnable with `--version 1`.

```bash
python3 add_claim_chain.py                       # once: adds parent claims to the test cases
python3 agent.py 1                               # v2 on one case, check it looks right
python3 evaluate.py --version 2 --limit 22       # same 22 cases as v1
python3 compare.py                               # BM25 vs v1 vs v2 table -> results/comparison.md
python3 diagnose.py results/agent_groq_v2_r1.json > diagnose_v2.txt
```
