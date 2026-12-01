import importlib
import time
from pathlib import Path

from search.hybrid_search import CANDIDATES, hybrid_search
from search.search_baselines import QUESTIONS, TOP_K

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
KEEP = 5
RESULTS_FILE = Path("results") / "search" / "rerank_comparison.md"

_model = None


def get_model():
    global _model
    if _model is None:
        CrossEncoder = importlib.import_module("sentence_transformers").CrossEncoder
        _model = CrossEncoder(MODEL_NAME)
    return _model


def rerank(query, chunks, k=KEEP):
    pairs = [(query, chunk["text"]) for chunk in chunks]
    scores = get_model().predict(pairs)
    order = sorted(range(len(chunks)), key=lambda index: scores[index], reverse=True)
    return [chunks[index] for index in order[:k]]


def find_rank(results, source, must_contain):
    for rank, chunk in enumerate(results, start=1):
        if chunk["source"] == source and must_contain in chunk["text"]:
            return rank
    return None


def average(numbers):
    if not numbers:
        return 0.0
    return sum(numbers) / len(numbers)


def show(rank):
    return str(rank) if rank else "-"


def main():
    print(f"Loading {MODEL_NAME} ...")
    get_model().predict([("warm up", "warm up")])
    hybrid_search("warm up", k=CANDIDATES)

    rows = []
    for _, question, source, must_contain in QUESTIONS:
        start = time.perf_counter()
        candidates = hybrid_search(question, k=CANDIDATES)
        search_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()
        reranked = rerank(question, candidates, k=len(candidates))
        rerank_ms = (time.perf_counter() - start) * 1000

        before = find_rank(candidates, source, must_contain)
        after = find_rank(reranked, source, must_contain)
        rows.append((question, before, after, search_ms, rerank_ms))
        print(f"before {show(before):>2} -> after {show(after):>2} | +{rerank_ms:4.0f} ms | {question}")

    found = [row for row in rows if row[1]]
    before_avg = average([row[1] for row in found])
    after_avg = average([row[2] for row in found])
    search_avg = average([row[3] for row in rows])
    rerank_avg = average([row[4] for row in rows])
    total = len(rows)
    hybrid_hits = sum(1 for row in rows if row[1] and row[1] <= TOP_K)
    rerank_hits = sum(1 for row in rows if row[2] and row[2] <= TOP_K)
    kept = sum(1 for row in rows if row[2] and row[2] <= KEEP)

    rank_line = f"Correct chunk rank: before reranking avg {before_avg:.1f} -> after reranking avg {after_avg:.1f}"
    latency_line = f"Extra latency: +{rerank_avg:.0f} ms per question (hybrid search alone: {search_avg:.0f} ms)"
    hits_line = f"Hit rate @3 -> Hybrid: {hybrid_hits}/{total} | Hybrid + rerank: {rerank_hits}/{total}"

    print()
    print(rank_line)
    print(latency_line)
    print(hits_line)
    print(f"Correct chunk in the hybrid top {CANDIDATES}: {len(found)}/{total} | kept in the reranked top {KEEP}: {kept}/{total}")

    lines = ["# Cross-encoder reranking", "",
             f"Hybrid search (weight 0.5) returns the top {CANDIDATES}, {MODEL_NAME} reranks them and we keep the top {KEEP}.", "",
             rank_line, "", latency_line, "", hits_line, "",
             f"Correct chunk in the hybrid top {CANDIDATES}: {len(found)}/{total}. Averages use only those questions.", "",
             "| Question | Rank before | Rank after | In top 5 | Rerank ms |", "|---|---|---|---|---|"]
    for question, before, after, search_ms, rerank_ms in rows:
        in_top = "Y" if after and after <= KEEP else "N"
        lines.append(f"| {question} | {show(before)} | {show(after)} | {in_top} | {rerank_ms:.0f} |")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved the table in {RESULTS_FILE}")


if __name__ == "__main__":
    main()
