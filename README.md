# Enterprise RAG

[![tests](https://github.com/kirubakaranp-tech/enterprise-rag/actions/workflows/tests.yml/badge.svg)](https://github.com/kirubakaranp-tech/enterprise-rag/actions/workflows/tests.yml)

An HR assistant for a sample company, Northwind Software. It answers employee questions from
policy PDFs, CSV exports and a read-only HR database, and every step is measured: keyword vs
vector search, rank fusion, reranking, a 30-question golden dataset and RAGAS.

Each task was built on its own branch and merged into `main` with a pull request.

## Contents

- [How it works](#how-it-works)
- [Results at a glance](#results-at-a-glance)
- [Setup](#setup)
- [Run](#run)
- [Multi-source ingestion](#multi-source-ingestion)
- [SQL tools and question routing](#sql-tools-and-question-routing)
- [BM25 and vector search baselines](#bm25-and-vector-search-baselines)
- [Hybrid search with rank fusion](#hybrid-search-with-rank-fusion)
- [Cross-encoder reranking](#cross-encoder-reranking)
- [Configurable retrieval pipeline](#configurable-retrieval-pipeline)
- [Golden dataset](#golden-dataset)
- [RAGAS evaluation](#ragas-evaluation)
- [Configuration variants](#configuration-variants)
- [Failure analysis](#failure-analysis)
- [Experiment log](#experiment-log)
- [Client report](#client-report)
- [Project structure](#project-structure)
- [Tests](#tests)

## How it works

```mermaid
flowchart LR
    PDF["Policy PDFs"] --> ING["ingestion/ingest.py<br/>chunks + sha256 registry"]
    CSV["CSV exports"] --> ING
    ING --> STORE[("Chroma")]
    Q["Question"] --> BM25["BM25 search"]
    Q --> VEC["Vector search"]
    STORE --> BM25
    STORE --> VEC
    BM25 --> RRF["Rank fusion (RRF)<br/>20 candidates"]
    VEC --> RRF
    RRF --> RERANK["Cross-encoder reranker<br/>top 3"]
    RERANK --> LLM["LLM on Groq<br/>answers only from the context"]
    LLM <--> SQL["SQL tools<br/>read-only hr_db"]
    LLM --> ANSWER["Answer + sources"]
```

1. `ingestion/ingest.py` reads the PDFs page by page, turns every CSV row into a sentence, splits the text into
   chunks and stores them in Chroma. Unchanged files are skipped.
2. For a question, BM25 and vector search each return 20 candidates, rank fusion merges the two
   lists and the cross-encoder keeps the best 3.
3. The LLM answers only from those chunks, and calls the read-only SQL tools for questions about
   one employee's data. If the answer is not there, it says `I don't know`.
4. All retrieval settings (BM25, vectors, reranker, `top_k`, `chunk_size`) come from `config.yaml`.

## Results at a glance

| Step | Result | Details |
|---|---|---|
| BM25 vs vector search | hit rate @3: BM25 6/10, vector 8/10 | `results/search/retrieval_comparison.md` |
| Hybrid search (RRF, weight 0.5) | hit rate @3: 8/10 | `results/search/hybrid_comparison.md` |
| Hybrid + cross-encoder reranker | hit rate @3: 10/10, correct chunk at average rank 1.1 instead of 2.0, +236 ms per question | `results/search/rerank_comparison.md` |
| Golden dataset | 30 questions (15 PDF, 8 CSV, 7 SQL, 5 not answerable), 30/30 answers verified in the source | `golden/` |

The router evaluation, the reranker on/off answer comparison and the RAGAS scores are created by
`evaluation/eval_router.py`, `evaluation/compare_pipeline.py` and `evaluation/ragas_eval.py`. They call the LLM, so they need a Groq
key in `.env`.

## Setup

Tested with Python 3.13 on Windows.

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
copy .env.example .env
```

Fill in `.env`: your Groq key, your PostgreSQL admin password and a new password for `hr_readonly`.
PostgreSQL is only needed for the SQL tools. Ingestion, search, reranking and the golden dataset
check work without it.

## Run

Run every command from the project folder. `python -m ingestion.ingest` runs the file
`ingestion/ingest.py`.

```
python -m ingestion.ingest
```

The first run downloads the embedding model (about 80 MB) if it is not on your PC yet.

First run:

```
PDF: 4 files, 74 chunks
CSV: 2 files, 420 chunks
Skipped (unchanged): 0 | Time: ...
```

Second run, with no changes:

```
PDF: 0 files, 0 chunks
CSV: 0 files, 0 chunks
Skipped (unchanged): 6 | Time: 0s
```

Then the router:

```
python -m database.setup_db
python -m assistant.router "How many earned leave days does E001 have left?"
python -m evaluation.eval_router
```

Then the search comparisons:

```
python -m search.search_baselines
python -m search.hybrid_search
python -m search.rerank
python -m evaluation.compare_pipeline
```

The first `search/rerank.py` run downloads the cross-encoder (about 90 MB).

Then the evaluation:

```
python -m evaluation.validate_golden
python -m evaluation.ragas_eval 5
python -m evaluation.ragas_eval
python -m evaluation.run_variants
python -m evaluation.failure_analysis
python -m reporting.experiment_log
python -m reporting.client_report
```

## Multi-source ingestion

| Source | Files | How it is read | One chunk per |
|---|---|---|---|
| PDF policies | `data/pdfs/employee_handbook.pdf` (12 pages), `hr_compensation_policy.pdf` (5 pages), `it_security_policy.pdf` (6 pages), `policy_register.pdf` (policy codes like HR-204, added in the BM25 task) | PyMuPDF, page by page, with the section heading found by font size (Day 1) | about 300 characters of a page |
| CSV exports | `data/csv/employees.csv` (120 rows), `data/csv/leave_records.csv` (300 rows) | pandas, every row becomes a sentence | row |

CSV rows are turned into text that reads well for RAG, for example:

```
Employee Arun (E001) works in Sales, earns 30000 a month and joined on 2023-01-27.
Employee E019 took 1 day of Sick leave from 2026-09-10.
```

Empty cells are left out of the sentence instead of showing `nan`.

Every chunk is stored in Chroma (`chroma_db/`) with metadata:

| Source type | Metadata |
|---|---|
| PDF | `source`, `source_type`, `page`, `section`, `created` |
| CSV | `source`, `source_type`, `row`, `created` |

### Incremental indexing

`index_registry.json` keeps the sha256 hash of every file (Day 2). A file is only indexed again when
its hash changes; its old chunks are deleted first, so there are no duplicates. Unchanged files are
skipped and only get a new `last_synced_at`.

A file is also indexed again when the vector store has no chunks for it, for example after a fresh
clone or after deleting `chroma_db/`. `index_registry.json` is local state, so it is not committed.

## SQL tools and question routing

### Mock HR database

`database/setup_db.py` creates the PostgreSQL database `hr_db` from the two CSV files, so the numbers match:

| Table | What is in it |
|---|---|
| `employees` | id, name, department and joining date of the 120 employees |
| `leaves` | for every employee: Earned 18, Sick 10 and Casual 6 days, minus the days used in `leave_records.csv` |
| `payslips` | gross pay, deductions and net pay for 2026-01, 2026-02 and 2026-03 |

It also creates the user `hr_readonly`, which can only read.

### Three safe tools (`database/sql_tools.py`)

| Tool | Checks before the query runs |
|---|---|
| `get_leave_balance(emp_id)` | `emp_id` must look like `E001` |
| `get_payslip(emp_id, month)` | `emp_id` like `E001`, `month` like `2026-02` |
| `count_employees(department)` | one of the 6 departments |

Every tool runs one fixed query with placeholders on a read-only connection. A bad value never
reaches the database, and an unknown tool name returns an error instead of running anything.

### The router (`assistant/router.py`)

1. The model first decides the route with one word:
   - **rag** for a question about policies, answered from the PDF chunks in Chroma
   - **sql** for a question about specific data, answered with the tools
   - **both** for a question that needs a rule and data
2. For `rag` and `both`, the 3 best PDF chunks are added to the prompt.
3. For `sql` and `both`, the model gets the 3 tools and calls the ones it needs.
4. The answer comes only from the chunks and the tool results, otherwise `I don't know.`
5. The sources are printed for every answer, for example
   `employee_handbook.pdf p.3, hr_db: get_leave_balance(E001)`.

### Evaluation

`evaluation/eval_router.py` asks 8 questions (3 policy, 3 data, 2 mixed) and saves the table
`Question | Route chosen | Correct route (Y/N) | Answer correct (Y/N)` with the answers and sources in
`results/evaluation/router_eval.md`. The expected numbers for the data questions are read from the
database, so the check always matches the data.

## BM25 and vector search baselines

`search/search_baselines.py` compares two ways of finding chunks:

- `bm25_search(query, k)`: a BM25 index (`rank_bm25`) over all chunks in Chroma. The text is split
  into lowercase words, and codes like `HR-204`, ids like `E047` and dates stay as one word.
- `vector_search(query, k)`: Chroma's embedding search.

It asks 10 questions: 5 that need an exact keyword (policy codes, an employee id, a date, a product
name) and 5 that only match by meaning. A hit means the chunk with the answer is in the top 3.
The table `Question | BM25 hit (Y/N) | Vector hit (Y/N)` is saved in `results/search/retrieval_comparison.md`.

```
python -m ingestion.ingest
python -m search.search_baselines
```

### Results

Hit rate at top 3 with the real embedding model: **BM25 6/10, vector 8/10**
(full table in `results/search/retrieval_comparison.md`).

### Where each one wins

1. BM25 wins when only an exact token matters: it found employee E047, while vectors missed it, because for an embedding "E047" looks almost the same as any other id.
2. Vectors win on meaning: "fake email" found the phishing rules, "promoted" found the promotion increase and "keep coming late" found the late-arrival rule, where BM25 had no matching words.
3. Vectors also found HR-204 and IT-117, because the words around the code (policy, owner) helped, while BM25 lost IT-117 to a chunk that just repeats the common words "who" and "owns".
4. BM25 found "unused vacation days" by matching "unused" and "days" when vectors missed it, so each method catches different questions, which is why combining them (hybrid search) helps.

## Hybrid search with rank fusion

`search/hybrid_search.py` combines both result lists with Reciprocal Rank Fusion. Each method returns its
top 20 chunks, and every chunk gets points for its rank in each list:

```
score = weight * 1 / (60 + rank in BM25)  +  (1 - weight) * 1 / (60 + rank in vector)
```

- `weight` is the share of BM25: `1.0` is pure BM25, `0.0` is pure vector search.
- With `weight=0.5` this is plain RRF, `sum(1 / (60 + rank))`, just halved, so the order is the same.
- A chunk that both methods find gets points twice, so it moves to the top.

`python -m search.hybrid_search` re-runs the same 10 questions, tries the weights 0.0 to 1.0, picks the best
one and compares the hit rate at top 3 of BM25, vector and hybrid search. If several weights tie,
the one closest to 0.5 wins. The results are saved in `results/search/hybrid_comparison.md`.

### Results

```
Hit rate @3 -> BM25: 6/10 | Vector: 8/10 | Hybrid: 8/10
```

| BM25 weight | 0.0 | 0.2 | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| Hybrid hits @3 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 6 |

Compared with vector search alone, hybrid search gained "unused vacation days" (found by BM25) but
lost "fake email", and both still missed employee E047.

### Best weight: 0.5

- Every weight from 0.0 to 0.8 gives 8/10, and only pure BM25 (1.0) is worse, so mixing in vector
  search is what matters most.
- Among the tied weights, 0.5 is plain RRF and does not lean on one method. On these 10 questions the
  two methods are equally useful (each one finds questions the other misses), so a balanced weight is
  the safest choice for new questions.

### Why hybrid did not beat vector search here

With the constant 60 in `1 / (60 + rank)`, rank 1 and rank 3 score almost the same (1/61 and 1/63).
A chunk that is only fairly high in both lists (for example rank 8 in each, 2/68) beats a chunk that
is first in one list only (1/61). So the chunks that only one method found, like E047 (BM25) and the
phishing chunk (vector), were pushed out of the top 3 by chunks that appear in both lists. RRF helps
most when the right answer is found by both methods; with a small top 3 and only 10 questions it can
also lose a few answers that a single method had.

## Cross-encoder reranking

`search/rerank.py` adds a second step after hybrid search:

1. Hybrid search (weight 0.5) returns the top 20 chunks.
2. The cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` reads the question together with each of
   the 20 chunks and gives every pair a relevance score.
3. The chunks are sorted by that score and we keep the top 5.

`python -m search.rerank` runs the same 10 questions. For each one it prints the position of the correct
chunk before and after reranking and how many milliseconds the reranking took. At the end it prints
the average rank before and after, the extra latency per question, and the hit rate at top 3 with and
without reranking. If the correct chunk is not in the hybrid top 20, it is shown as `-` and left out
of the averages. The results are saved in `results/search/rerank_comparison.md`.

### Results

```
Correct chunk rank: before reranking avg 2.0 -> after reranking avg 1.1
Extra latency: +236 ms per question (hybrid search alone: 251 ms)
Hit rate @3 -> Hybrid: 8/10 | Hybrid + rerank: 10/10
```

- The correct chunk was in the hybrid top 20 for all 10 questions, and after reranking it was first
  for 9 of them and second for the phishing question.
- The two answers that RRF had pushed out of the top 3 came back: employee E047 (rank 6 -> 1) and
  the fake email question (rank 4 -> 2).
- The cost is about 0.24 seconds per question on the CPU, about the same time as the search itself.

### Bi-encoder vs cross-encoder

- A bi-encoder (our embedding model) turns the question and each chunk into vectors separately, so
  the chunk vectors are computed once at ingestion and search is just a fast vector comparison.
- A cross-encoder reads the question and the chunk together in one pass, so it sees how the words
  relate to each other and scores relevance more accurately, but it must run once per pair at query time.
- That is why we use the fast bi-encoder (with BM25) to find 20 candidates and the slower, more
  accurate cross-encoder only to reorder those 20.

### Retrieval depth and latency

Reranking can only move up a chunk that is already in the 20 candidates, so a larger depth finds more
answers but makes the cross-encoder do more work. With 20 candidates the reranker scores 20 pairs per
question on the CPU, and that time is the extra latency.

## Configurable retrieval pipeline

The retrieval settings live in `config.yaml`, not in the code. `assistant/config.py` reads the file and stops
with a clear message if a setting is missing, unknown or has the wrong type.

| Setting | Meaning |
|---|---|
| `use_bm25` | use BM25 keyword search |
| `use_vector` | use vector search (at least one of the two must be on) |
| `use_reranker` | rerank the candidates with the cross-encoder |
| `top_k` | how many chunks go to the LLM |
| `candidates` | how many chunks each method returns before fusion and reranking |
| `bm25_weight` | share of BM25 in the hybrid score |
| `chunk_size` | maximum characters per PDF chunk |

The end-to-end pipeline (`assistant/pipeline.py`) is: ingest (unchanged files are skipped) -> retrieve with the
settings -> rerank if `use_reranker` is on -> keep `top_k` chunks -> the LLM answers only from them,
and from the SQL tools for questions about employee data. `search/retrieval.py` picks hybrid, BM25 only or
vector only from the two `use_` flags. The registry also saves the `chunk_size`, so changing it
re-indexes every file on the next run.

```
python -m assistant.pipeline "Can I keep my unused vacation days for next year?"
```

### Reranker on vs off

`python -m evaluation.compare_pipeline` answers 5 questions twice, with `use_reranker` off and on, and keeps the
other settings from `config.yaml`. It saves `results/evaluation/pipeline_comparison.md` with the expected answer,
whether the answer chunk reached the LLM, the answer and its sources. The Quality column is graded by
hand: correct / partly correct / wrong.

### Default configuration

```
use_bm25: true, use_vector: true, use_reranker: true, top_k: 3, candidates: 20, bm25_weight: 0.5, chunk_size: 300
```

- **Both BM25 and vector search on:** each one finds questions the other misses (codes and employee
  IDs for BM25, reworded questions for vectors), and pure BM25 was the weakest setting (6/10).
- **bm25_weight 0.5:** every weight from 0.0 to 0.8 tied at 8/10, so we keep plain, balanced RRF.
- **Reranker on, 20 candidates:** it raised the hit rate @3 from 8/10 to 10/10 and the average rank
  of the correct chunk from 2.0 to 1.1. All 10 answers were inside the top 20, so 20 candidates is
  deep enough. The extra 236 ms per question is small next to the LLM call, which takes seconds.
- **top_k 3:** all hit rates were measured at top 3, and 3 short chunks give the LLM enough context
  without long prompts.
- **chunk_size 300:** one rule or one table row fits in a chunk, so a retrieved chunk usually holds a
  whole answer.

## Golden dataset

`golden/golden_30.jsonl` holds 30 questions with known answers, used to evaluate the assistant:
15 from the PDFs, 8 from the CSV files and 7 for the SQL tools. 5 of them cannot be answered from
our data, and their ground truth is `I don't know`. Each line has `question`, `ground_truth`,
`source` and `page`:

```
{"question": "What is the hotel limit per day in a metro city?", "ground_truth": "Rs 6,000 per day (Rs 4,000 in other cities).", "source": "employee_handbook.pdf", "page": 10}
```

For CSV questions `page` is the row number in the file, and for SQL questions `source` is the tool
call (for example `hr_db: get_payslip(E022, 2026-02)`) and `page` is `null`.

```
python -m evaluation.validate_golden
```

The script checks every answer against its source: the numbers, dates and codes must be on the
given page or row, the SQL answers are worked out again from the CSV files, and the `I don't know`
questions must really have no answer in the data. `golden/VALIDATION.md` explains how the answers were
validated, and `golden/peer_review.md` is the review sheet for 10 of the questions.

## RAGAS evaluation

`evaluation/ragas_eval.py` evaluates the whole assistant on the golden dataset with RAGAS 0.4:

1. `run_pipeline_for_dataset()` asks every golden question to the pipeline (retrieval from
   `config.yaml`, the reranker and the SQL tools) and saves `question`, `answer`, `contexts` and
   `ground_truth` in `results/evaluation/ragas_run.jsonl`. The contexts are the retrieved chunks plus the
   results of any SQL tool the LLM called.
2. A judge LLM scores each answer with 4 metrics:

| Metric | Question it answers | Needs |
|---|---|---|
| faithfulness | Is every claim in the answer supported by the contexts? | answer, contexts |
| answer relevancy | Does the answer address the question? | question, answer, embeddings |
| context precision | Are the useful chunks ranked at the top? | contexts, ground truth |
| context recall | Do the contexts contain everything in the ground truth? | contexts, ground truth |

### Setup

- **Judge LLM:** Groq `openai/gpt-oss-20b` (set `JUDGE_MODEL` in `.env`), called through
  `llm_factory` with JSON mode and low reasoning effort. The answers come from `gpt-oss-120b`, and
  on Groq's free plan every model has its own limit (8,000 tokens a minute, 200,000 a day), so
  the judge does not use up the assistant's limit.
- **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2`, running locally, only for answer relevancy.
- **Saving tokens:**
  - `strictness=1` for answer relevancy (one generated question instead of three).
  - The questions are scored one at a time, and the client retries when Groq says "too many requests".
  - The judge's replies are cached in `.ragas_cache/`, so running it again (for example 30 after 5)
    does not pay for the same calls twice.
- **Not answerable questions:** the 5 `I don't know` questions are not sent to the judge, because
  the 4 metrics need a real answer and real ground truth. Instead we check that the assistant said
  `I don't know`.

```
python -m evaluation.ragas_eval 5     first 5 questions, to test the setup
python -m evaluation.ragas_eval       all 30 questions
```

It prints the 4 metrics for each question and the averages, and saves the table in
`results/evaluation/ragas_results.md`. If Groq's daily limit for the judge is used up, it stops with a message;
run it again the next day and the cached calls are not paid again. If a metric fails for a question (for example the judge returned bad
JSON), the error is printed, the score is shown as `n/a` and the average uses the other questions.

## Configuration variants

`evaluation/run_variants.py` is a controlled experiment. Three retrieval settings answer the same 30 golden
questions with the same LLM, prompt, judge, `top_k` (3) and `candidates` (20), and RAGAS scores each
of them. Only these settings change:

| Variant | chunk_size | Search | Reranker |
|---|---|---|---|
| A | 256 | vector only | off |
| B | 512 | hybrid (BM25 + vector, RRF weight 0.5) | off |
| C | 512 | hybrid (BM25 + vector, RRF weight 0.5) | on |

B and C differ only in the reranker, so the gap between them is the reranker's effect. A and B
differ in both the chunk size and the search method, so that gap shows the two changes together.
`chunk_size` only changes the PDF chunks (every CSV row is always one chunk), and each variant
re-indexes the documents with its own chunk size automatically.

For every question the script saves the answer, the contexts, the time for the whole answer, the
retrieval time (including the reranker) and the tokens the answer used. The judge's tokens are
counted too. The cost uses Groq's paid prices per million tokens: `gpt-oss-120b` $0.15 input and
$0.60 output, `gpt-oss-20b` $0.075 and $0.30. On the free plan every run costs nothing.

```
python -m evaluation.run_variants          runs A, B and C (finished variants are skipped)
python -m evaluation.run_variants B        runs only variant B
python -m evaluation.run_variants report   only builds the table and the chart from the saved results
```

It saves `results/evaluation/variants_comparison.md` (the comparison table and the variant with the highest
average score) and `results/evaluation/variants_chart.png` (a bar chart of the 4 metrics for the 3 variants).
The time in the table is the median per question, because a few calls wait for Groq's
per-minute limit and would pull an average up.

On Groq's free plan each model can use 200,000 tokens a day, and the 3 variants need more judge
tokens than that, so the experiment takes more than one day. When the daily limit stops it,
everything finished is already saved in `results/evaluation/variants/A.json`, `B.json` and `C.json`, and the
same command continues where it stopped. To run a variant again from the start, delete its file.

## Failure analysis

`evaluation/failure_analysis.py` takes the best variant from `evaluation/run_variants.py` (the one with the highest average
of the 4 metrics), finds its 8 worst questions (lowest average of their 4 RAGAS scores, or a wrong
`I don't know`) and sorts each one into a type:

| Type | How it is detected | Fix |
|---|---|---|
| Retrieval failure | context recall below 0.5: the facts never reached the LLM | `top_k` 3 -> 5: the LLM gets 5 reranked chunks instead of 3 |
| Generation failure | the facts were in the context but faithfulness or relevancy was low, or the LLM did not call the SQL tool for employee data, or it answered a question that has no answer | a new answer prompt: call the SQL tool first for employee data, answer every part, copy numbers, dates and codes exactly, add nothing else |

Only those 8 questions are answered again, each with the fix for its type, and scored again with
RAGAS. The report shows the reason for every question, the answer before and after, the 4 metrics
before -> after and the average change for each type.

```
python -m evaluation.failure_analysis      uses the best finished variant
python -m evaluation.failure_analysis C    uses variant C
```

It saves `results/evaluation/failure_analysis.md` (the failure table and the before/after scores) and
`results/evaluation/failure_analysis.json` (all the answers, contexts and scores).

### What I would still improve with more time

1. **Run the fixes on all 30 questions**, not only the 8, to check that they do not make the other
   22 worse. Only then make `top_k` 5 and the new prompt the defaults.
2. **Check the judge.** The type comes from context recall, which the judge model decides. I would
   read a sample of its verdicts by hand and compare with a stronger judge model.
3. **Better retrieval:** split the PDFs by section so a whole rule or table stays in one chunk,
   rewrite reworded questions before searching ("fake email" -> "phishing"), and send policy codes
   and employee IDs to an exact-match lookup.
4. **Better generation:** add one or two example answers to the prompt for two-part questions, and
   check automatically that every number in an answer appears in the context.
5. **A bigger golden set with repeated runs.** 30 questions is small, and the LLM and the judge give
   slightly different results each run, so I would add more questions and run each test 2 or 3
   times to see which differences are real.

## Experiment log

`experiments.md` is the experiment log: one row per experiment with the date, the configuration
change, the metrics, what changed compared with the experiment before, the decision and one line of
learning. It covers the search experiments (BM25 vs vector, hybrid, reranker), the 3 variants and
the failure-fix re-run.

`python -m reporting.experiment_log` writes it from the saved results in `results/`, so the numbers in the log
are always the numbers of the real runs. An experiment without results yet is listed as
`not run yet` with the command that runs it. The date of each row is the date its result file was
committed (or saved, if it is not committed yet).

For reproducibility the log also records:

- the git commit of the code, marked if there are uncommitted code changes
- the Python version and the operating system
- the exact models: the answer LLM and the judge on Groq, the Chroma embedding model, and the
  cross-encoder and the RAGAS embedding model with their Hugging Face revision
- the exact version of every library, also written to `requirements-lock.txt`
  (`pip install -r requirements-lock.txt` installs the same versions)
- the default settings from `config.yaml`
- a sha256 of every input file (the golden dataset, the PDFs and the CSVs)

After every new experiment: commit the code, run `python -m reporting.experiment_log`, and commit
`experiments.md` and `requirements-lock.txt` together with the new results.

## Client report

`python -m reporting.client_report` writes a 2-page report for a non-technical client from the saved results:

- `results/report/client_report.pdf`: the summary in business terms (for example "faithfulness 0.89" becomes
  "about 9 out of 10 answers are fully supported by company documents"), the 4 measures in plain words,
  retrieval precision explained with a librarian example and compared across the 3 set-ups, one chart,
  the recommended configuration with its speed and cost per 1,000 questions, "Can we trust it?",
  "What if it is wrong?", known limitations and next steps
- `results/report/client_chart.png`: the chart, with plain labels instead of metric names
- `results/report/client_presentation_notes.md`: what to say in each minute of a 5-minute presentation,
  and short answers to "Can we trust it?" and "What if it is wrong?"

The answer to "Can we trust it?" and the recommendation follow the real faithfulness score: "Mostly"
from 0.85, "Partly" from 0.7, otherwise "Not on its own yet". Run it after `evaluation/run_variants.py` (and
`evaluation/failure_analysis.py`, which adds the before/after of the fixes).

## Project structure

The code is grouped by stage, one folder per stage. Run every command from the project folder with
`python -m folder.file` (without `.py`), for example `python -m ingestion.ingest`.

```
enterprise-rag/
├── ingestion/                 read the documents and fill the vector store
│   ├── pdf_loader.py          reads a PDF page by page with its section heading
│   ├── csv_loader.py          turns CSV rows into sentences
│   ├── chunking.py            splits text into chunks
│   ├── registry.py            sha256 hashes and index_registry.json
│   ├── vector_store.py        saves chunks in Chroma
│   └── ingest.py              runs everything and prints the summary
├── database/                  the mock HR database
│   ├── hr_db.sql              the tables
│   ├── setup_db.py            creates hr_db from the CSV files and the read-only user
│   └── sql_tools.py           the 3 safe SQL tools
├── search/                    finding the right chunks
│   ├── search_baselines.py    BM25 and vector search, compared on 10 questions
│   ├── hybrid_search.py       combines both with reciprocal rank fusion and picks the best weight
│   ├── rerank.py              reranks the hybrid top 20 with a cross-encoder
│   └── retrieval.py           BM25, vector or hybrid search, with or without the reranker
├── assistant/                 answering questions
│   ├── config.py              reads and checks config.yaml
│   ├── llm.py                 calls the LLM on Groq and counts the tokens
│   ├── rag_search.py          finds the best policy chunks for the router
│   ├── router.py              chooses rag, sql or both and writes the answer with sources
│   └── pipeline.py            end to end: ingest, retrieve, answer with the LLM and the SQL tools
├── evaluation/                measuring the quality
│   ├── eval_router.py         tests the router on 8 questions
│   ├── compare_pipeline.py    5 questions with the reranker off and on
│   ├── validate_golden.py     checks every golden answer against its source
│   ├── ragas_eval.py          runs the golden questions and scores them with RAGAS
│   ├── run_variants.py        runs 3 retrieval variants and compares them
│   └── failure_analysis.py    finds the 8 worst questions, fixes them by type and scores them again
├── reporting/                 telling the results
│   ├── experiment_log.py      writes experiments.md and requirements-lock.txt
│   └── client_report.py       writes the 2-page client report, its chart and the presentation notes
├── data/                      the 4 policy PDFs (pdfs/) and the 2 CSV exports (csv/)
├── golden/                    golden_30.jsonl, the validation note and the peer review sheet
├── results/                   everything the scripts save
│   ├── search/                retrieval, hybrid and rerank comparisons
│   ├── evaluation/            router, pipeline, RAGAS, variants and failure analysis results
│   └── report/                the client report, its chart and the presentation notes
├── tests/                     tests with fake models (fakes.py) and shared fixtures (conftest.py)
├── .github/workflows/         runs the tests on GitHub for every push and pull request
├── config.yaml                the retrieval settings
├── experiments.md             the experiment log
├── requirements.txt           the libraries to install
├── requirements-lock.txt      the exact versions used for the results
└── .env.example               the settings to copy into .env
```

## Tests

```
python -m pytest
```

The tests use a fake embedding model, a fake cross-encoder and a fake judge LLM, so they need no API
key, database or model download. GitHub Actions runs them, together with `python -m evaluation.validate_golden`,
for every push to `main` and every pull request; the badge at the top shows the result.
