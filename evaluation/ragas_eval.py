import asyncio
import json
import math
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI
from ragas.cache import DiskCacheBackend
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.llms import llm_factory
from ragas.metrics.collections import AnswerRelevancy, ContextPrecision, ContextRecall, Faithfulness

from assistant.config import describe, load_config
from assistant.pipeline import answer_question
from evaluation.validate_golden import load_golden
from ingestion.ingest import ingest_all

load_dotenv()
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE_FOLDER = ".ragas_cache"
RUN_FILE = Path("results") / "evaluation" / "ragas_run.jsonl"
RESULTS_FILE = Path("results") / "evaluation" / "ragas_results.md"
METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
NO_ANSWER = "I don't know"

judge_usage = {"prompt_tokens": 0, "completion_tokens": 0}


class DailyLimitReached(Exception):
    pass


def is_no_answer(text):
    return text.replace("’", "'").strip().rstrip(".").lower() == NO_ANSWER.lower()


def run_pipeline_for_dataset(items, config):
    rows = []
    for number, item in enumerate(items, start=1):
        result = answer_question(item["question"], config, use_sql_tools=True)
        rows.append({
            "question": item["question"],
            "answer": result["answer"],
            "contexts": result["contexts"],
            "ground_truth": item["ground_truth"],
        })
        print(f"[{number}/{len(items)}] {item['question']}\n        -> {result['answer']}")

    RUN_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(RUN_FILE, "w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def count_judge_tokens(client):
    create = client.chat.completions.create

    async def create_and_count(*args, **kwargs):
        response = await create(*args, **kwargs)
        if getattr(response, "usage", None):
            judge_usage["prompt_tokens"] += response.usage.prompt_tokens
            judge_usage["completion_tokens"] += response.usage.completion_tokens
        return response

    client.chat.completions.create = create_and_count
    return client


def make_judge():
    client = count_judge_tokens(AsyncOpenAI(max_retries=10))
    options = {"max_tokens": 4096}
    if "gpt-oss" in JUDGE_MODEL:
        options["reasoning_effort"] = "low"
    return llm_factory(JUDGE_MODEL, client=client, cache=DiskCacheBackend(CACHE_FOLDER), **options)


def make_metrics(llm, embeddings):
    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings, strictness=1),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


async def score_row(metrics, row):
    inputs = {
        "faithfulness": {"user_input": row["question"], "response": row["answer"], "retrieved_contexts": row["contexts"]},
        "answer_relevancy": {"user_input": row["question"], "response": row["answer"]},
        "context_precision": {"user_input": row["question"], "reference": row["ground_truth"], "retrieved_contexts": row["contexts"]},
        "context_recall": {"user_input": row["question"], "reference": row["ground_truth"], "retrieved_contexts": row["contexts"]},
    }
    scores = {}
    for name in METRICS:
        try:
            value = (await metrics[name].ascore(**inputs[name])).value
            scores[name] = None if value is None or math.isnan(value) else float(value)
        except Exception as error:
            if "per day" in str(error):
                raise DailyLimitReached(str(error)) from error
            scores[name] = None
            print(f"        {name} failed: {type(error).__name__}: {str(error)[:200]}")
    return scores


async def score_rows(metrics, rows):
    results = []
    for number, row in enumerate(rows, start=1):
        if is_no_answer(row["ground_truth"]):
            correct = is_no_answer(row["answer"])
            results.append({"no_answer_expected": True, "said_i_dont_know": correct})
            print(f"[{number}/{len(rows)}] not answerable -> said I don't know: {'Y' if correct else 'N'}")
            continue
        scores = await score_row(metrics, row)
        results.append(scores)
        shown = " | ".join(f"{name}: {show(scores[name])}" for name in METRICS)
        print(f"[{number}/{len(rows)}] {shown}")
    return results


def show(value):
    return "n/a" if value is None else f"{value:.2f}"


def average(results, name):
    values = [result[name] for result in results if result.get(name) is not None]
    return sum(values) / len(values) if values else None


def write_report(rows, results, config):
    averages = {name: average(results, name) for name in METRICS}
    no_answer = [result for result in results if result.get("no_answer_expected")]
    abstained = sum(1 for result in no_answer if result["said_i_dont_know"])
    scored = len(results) - len(no_answer)

    lines = ["# RAGAS evaluation", "",
             f"Questions: {len(rows)} from golden_30.jsonl. Judge: {JUDGE_MODEL}. Embeddings: {EMBEDDING_MODEL}.",
             f"Retrieval: {describe(config)}.", "",
             "```",
             f"faithfulness: {show(averages['faithfulness'])} | answer_relevancy: {show(averages['answer_relevancy'])}",
             f"context_precision: {show(averages['context_precision'])} | context_recall: {show(averages['context_recall'])}",
             "```", "",
             f"Averages are over the {scored} answerable questions. "
             f"Not answerable: said I don't know for {abstained}/{len(no_answer)}.", "",
             "| # | Question | Answer | Faithfulness | Answer relevancy | Context precision | Context recall |",
             "|---|---|---|---|---|---|---|"]
    for number, (row, result) in enumerate(zip(rows, results), start=1):
        answer = row["answer"].replace("|", "/")
        if result.get("no_answer_expected"):
            mark = "correct I don't know" if result["said_i_dont_know"] else "should be I don't know"
            lines.append(f"| {number} | {row['question']} | {answer} | {mark} | | | |")
        else:
            values = " | ".join(show(result[name]) for name in METRICS)
            lines.append(f"| {number} | {row['question']} | {answer} | {values} |")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return averages, abstained, len(no_answer)


def main(limit=None, llm=None, embeddings=None):
    config = load_config()
    items = load_golden()[:limit] if limit else load_golden()
    ingest_all(config["chunk_size"])

    print(f"\nRunning the pipeline for {len(items)} questions ...")
    rows = run_pipeline_for_dataset(items, config)

    print(f"\nScoring with RAGAS (judge: {JUDGE_MODEL}) ...")
    llm = llm or make_judge()
    embeddings = embeddings or HuggingFaceEmbeddings(model=EMBEDDING_MODEL)
    try:
        results = asyncio.run(score_rows(make_metrics(llm, embeddings), rows))
    except DailyLimitReached as error:
        print(f"\nStopped: Groq's daily limit for the judge model is used up.\n{error}")
        print("Run the same command again tomorrow. The judge's finished calls are cached in .ragas_cache.")
        return None

    averages, abstained, no_answer = write_report(rows, results, config)
    print()
    print(f"faithfulness: {show(averages['faithfulness'])} | answer_relevancy: {show(averages['answer_relevancy'])}")
    print(f"context_precision: {show(averages['context_precision'])} | context_recall: {show(averages['context_recall'])}")
    if no_answer:
        print(f"Not answerable questions: said I don't know for {abstained}/{no_answer}")
    print(f"Saved {RUN_FILE} and {RESULTS_FILE}")
    return averages


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
