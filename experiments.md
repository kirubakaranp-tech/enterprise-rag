# Experiment log

One row per experiment. This file is written by `python -m reporting.experiment_log` from the saved
results in `results/`, so run it again after every new experiment and commit it with the code.

| # | Date | Experiment | Configuration change | Metrics | What changed | Decision | Learning |
|---|---|---|---|---|---|---|---|
| 1 | 2026-12-01 | BM25 vs vector search | BM25 only vs vector only (chunk 300, top 3, 10 test questions) | hit rate @3: BM25 6/10, vector 8/10 | first baseline | keep both methods and combine them | BM25 wins on exact codes and employee IDs, vectors win on reworded questions. |
| 2 | 2026-12-01 | Hybrid search (RRF) | BM25 + vector with reciprocal rank fusion (k = 60), BM25 weight 0.0 to 1.0 | hit rate @3: hybrid 8/10 at weight 0.5 | hybrid 8/10 vs vector 8/10 (+0) | keep BM25 weight 0.5 | With k = 60 rank 1 and rank 3 score almost the same, so chunks found by both methods push out a top hit found by only one. |
| 3 | 2026-12-01 | Cross-encoder reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 reranks the hybrid top 20 | hit rate @3: 10/10, correct chunk avg rank 1.1, +236 ms per question | hit rate 8/10 -> 10/10, avg rank 2.0 -> 1.1 | reranker on by default | Reading the question and the chunk together fixes the order RRF got wrong, for about a quarter of a second. |
| 4 | - | Variant A | chunk 256 + vector only | not run yet: `python -m evaluation.run_variants A` |  |  |  |
| 5 | - | Variant B | chunk 512 + hybrid | not run yet: `python -m evaluation.run_variants B` |  |  |  |
| 6 | - | Variant C | chunk 512 + hybrid + reranker | not run yet: `python -m evaluation.run_variants C` |  |  |  |
| 7 | - | Failure-fix re-run | fixes for the 8 worst questions of the best variant | not run yet: `python -m evaluation.failure_analysis` |  |  |  |

## Versions

| Item | Version |
|---|---|
| Code (git commit) | 8dbc78a |
| Python | 3.13.5 |
| Operating system | Windows-11-10.0.26200-SP0 |
| Answer LLM | openai/gpt-oss-120b on Groq |
| Judge LLM (RAGAS) | openai/gpt-oss-20b on Groq |
| Embedding model (Chroma) | all-MiniLM-L6-v2, ONNX model of chromadb 1.5.9 |
| Cross-encoder | cross-encoder/ms-marco-MiniLM-L-6-v2, revision 233902d25c44 |
| Embeddings for answer relevancy | sentence-transformers/all-MiniLM-L6-v2, not downloaded on this PC yet |

| Library | Version |
|---|---|
| pymupdf | 1.28.2 |
| pandas | 2.3.2 |
| chromadb | 1.5.9 |
| rank_bm25 | 0.2.2 |
| sentence-transformers | 6.3.0 |
| psycopg | 3.2.9 |
| psycopg-binary | 3.2.9 |
| openai | 3.60.0 |
| python-dotenv | 1.2.4 |
| pyyaml | 6.0.3 |
| ragas | 0.4.4 |
| matplotlib | 3.11.2 |
| reportlab | 4.4.4 |
| pytest | 9.1.1 |
| torch | 2.15.0 |
| instructor | 1.18.0 |
| huggingface-hub | 2.4.0 |

The same library versions are in `requirements-lock.txt`: `pip install -r requirements-lock.txt` installs them exactly.

## Default settings

From `config.yaml`:

```
use_bm25: true
use_vector: true
use_reranker: true
top_k: 3
candidates: 20
bm25_weight: 0.5
chunk_size: 300
```

## Data

sha256 (first 12 characters) of every input file. A different value means the data changed.

| File | sha256 |
|---|---|
| golden/golden_30.jsonl | e37a39f6203f |
| data/csv/employees.csv | 28f1bac34469 |
| data/csv/leave_records.csv | d8e5d15955c4 |
| data/pdfs/employee_handbook.pdf | 8c7086ba0e50 |
| data/pdfs/hr_compensation_policy.pdf | ac947b02428f |
| data/pdfs/it_security_policy.pdf | 4b6654a0f223 |
| data/pdfs/policy_register.pdf | 7d27e3557beb |
