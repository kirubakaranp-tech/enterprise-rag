import asyncio
import json
import sys
from pathlib import Path

from openai import RateLimitError

from assistant.config import check_config
from assistant.pipeline import answer_question
from evaluation import ragas_eval, run_variants
from evaluation.validate_golden import load_golden
from ingestion.ingest import ingest_all

WORST_COUNT = 8
RECALL_LIMIT = 0.5
RETRIEVAL_FIX = {"top_k": 5}
RETRIEVAL_FIX_TEXT = "top_k 3 -> 5: give the LLM 5 reranked chunks instead of 3"
GENERATION_FIX_TEXT = "new answer prompt: use the SQL tools, answer every part, copy facts exactly"
FIXED_PROMPT = """You are the HR assistant of Northwind Software.
Use only the context below and the results of the database tools.
- For a question about one employee's leave or pay, or the number of employees in a department,
  call the database tool first.
- Answer every part of the question, and copy numbers, dates, codes and names exactly as they appear.
- Do not add anything that is not in the context or in the tool results.
- If the answer is not there, reply with exactly: I don't know.
Answer in one to three short sentences.

Context:
{context}"""
METRICS = list(run_variants.METRIC_NAMES)
RESULTS_FILE = Path("results") / "evaluation" / "failure_analysis.md"
DATA_FILE = Path("results") / "evaluation" / "failure_analysis.json"


def question_score(score):
    if score.get("no_answer_expected"):
        return 1.0 if score["said_i_dont_know"] else 0.0
    values = [score[name] for name in METRICS if score.get(name) is not None]
    return sum(values) / len(values) if values else 0.0


def finished_variants():
    total = len(load_golden())
    summaries = {}
    for name in run_variants.VARIANTS:
        state = run_variants.load_state(name)
        if state["answers"] and len(state["scores"]) == len(state["answers"]) == total:
            summaries[name] = run_variants.summarize(state)
    return summaries


def worst_questions(state, items, count=WORST_COUNT):
    rows = []
    for number, (answer, score) in enumerate(zip(state["answers"], state["scores"]), start=1):
        rows.append({
            "number": number,
            "question": answer["question"],
            "source": items[number - 1]["source"],
            "ground_truth": answer["ground_truth"],
            "answer": answer["answer"],
            "contexts": answer["contexts"],
            "before": score,
        })
    rows.sort(key=lambda row: question_score(row["before"]))
    return rows[:count]


def classify(row):
    score = row["before"]
    if score.get("no_answer_expected"):
        return "generation", "should have said I don't know, but answered"
    used_tool = any(context.startswith("Result of") for context in row["contexts"])
    if row["source"].startswith("hr_db:") and not used_tool:
        return "generation", "did not call the SQL tool for employee data"
    recall = score.get("context_recall")
    if recall is not None and recall < RECALL_LIMIT:
        return "retrieval", f"context recall {recall:.2f}: the facts were not in the retrieved chunks"
    weakest = min(("faithfulness", "answer_relevancy"), key=lambda name: score.get(name) if score.get(name) is not None else 1.0)
    return "generation", (f"context recall {ragas_eval.show(recall)}: the facts were there, "
                          f"but {run_variants.METRIC_NAMES[weakest]} was {ragas_eval.show(score.get(weakest))}")


def rerun(row, settings):
    if row["type"] == "retrieval":
        fixed = dict(settings, **RETRIEVAL_FIX)
        check_config(fixed)
        result = answer_question(row["question"], fixed, use_sql_tools=True)
    else:
        result = answer_question(row["question"], settings, use_sql_tools=True, prompt=FIXED_PROMPT)
    return {"question": row["question"], "answer": result["answer"], "contexts": result["contexts"],
            "ground_truth": row["ground_truth"]}


async def score_again(rows, metrics):
    for row in rows:
        new = row["new"]
        if ragas_eval.is_no_answer(new["ground_truth"]):
            row["after"] = {"no_answer_expected": True, "said_i_dont_know": ragas_eval.is_no_answer(new["answer"])}
        else:
            row["after"] = await ragas_eval.score_row(metrics, new)
        print(f"  Q{row['number']}: {question_score(row['before']):.2f} -> {question_score(row['after']):.2f}")


def cell(score, name):
    return ragas_eval.show(score.get(name))


def said(score):
    return "Y" if score["said_i_dont_know"] else "N"


def change(before, after):
    return f"{before:.2f} -> {after:.2f} ({after - before:+.2f})"


def average(values):
    return sum(values) / len(values) if values else 0.0


def write_report(variant, rows):
    lines = ["# Failure analysis", "",
             f"The {len(rows)} worst questions of variant {variant} ({run_variants.VARIANTS[variant]['label']}), "
             "ranked by the average of their 4 RAGAS scores.", "",
             f"- Retrieval failure: context recall below {RECALL_LIMIT}, so the facts never reached the LLM. "
             f"Fix: {RETRIEVAL_FIX_TEXT}.",
             "- Generation failure: the facts were in the context (or a tool or \"I don't know\" was needed), "
             f"but the answer was wrong. Fix: {GENERATION_FIX_TEXT}.", "",
             "## Failure table", "",
             "| Q | Question | Type | Why | Answer before | Answer after |", "|---|---|---|---|---|---|"]
    for row in rows:
        before = row["answer"].replace("|", "/")
        after = row["new"]["answer"].replace("|", "/")
        lines.append(f"| {row['number']} | {row['question']} | {row['type']} | {row['reason']} | {before} | {after} |")

    lines += ["", "## Scores before -> after", "",
              "| Q | Type | Faith | Relevancy | Ctx-Prec | Ctx-Recall | Average |", "|---|---|---|---|---|---|---|"]
    for row in rows:
        if row["before"].get("no_answer_expected"):
            metrics = f"said I don't know: {said(row['before'])} -> {said(row['after'])} | | | "
        else:
            metrics = " | ".join(f"{cell(row['before'], name)} -> {cell(row['after'], name)}" for name in METRICS)
        lines.append(f"| {row['number']} | {row['type']} | {metrics} | "
                     f"{change(question_score(row['before']), question_score(row['after']))} |")

    lines += ["", "## Summary", "", "| Group | Questions | Average before -> after |", "|---|---|---|"]
    for group in ("retrieval", "generation", "all"):
        chosen = [row for row in rows if group == "all" or row["type"] == group]
        if chosen:
            before = average([question_score(row["before"]) for row in chosen])
            after = average([question_score(row["after"]) for row in chosen])
            lines.append(f"| {group} | {len(chosen)} | {change(before, after)} |")
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(arguments, judge=None, embeddings=None):
    finished = finished_variants()
    if arguments:
        variant = arguments[0].upper()
    elif finished:
        variant = run_variants.pick_best(finished)
    else:
        print("No finished variant yet. Run python -m evaluation.run_variants first.")
        return None
    if variant not in finished:
        print(f"Variant {variant} is not finished yet. Run python -m evaluation.run_variants {variant} first.")
        return None

    items = load_golden()
    state = run_variants.load_state(variant)
    settings = run_variants.settings_for(variant)
    rows = worst_questions(state, items)
    print(f"Variant {variant}: the {len(rows)} worst questions")
    for row in rows:
        row["type"], row["reason"] = classify(row)
        print(f"  Q{row['number']} | {question_score(row['before']):.2f} | {row['type']:10} | {row['reason']}")

    try:
        print("\nRe-running only these questions with the fixes ...")
        ingest_all(settings["chunk_size"])
        for row in rows:
            row["new"] = rerun(row, settings)
        print("Scoring again with RAGAS ...")
        judge = judge or ragas_eval.make_judge()
        embeddings = embeddings or ragas_eval.HuggingFaceEmbeddings(model=ragas_eval.EMBEDDING_MODEL)
        asyncio.run(score_again(rows, ragas_eval.make_metrics(judge, embeddings)))
    except (ragas_eval.DailyLimitReached, RateLimitError) as error:
        print(f"\nStopped by Groq's rate limit:\n{error}")
        print("Run the same command again later (tomorrow if the message says 'per day').")
        return None

    write_report(variant, rows)
    DATA_FILE.write_text(json.dumps({"variant": variant, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
    before = average([question_score(row["before"]) for row in rows])
    after = average([question_score(row["after"]) for row in rows])
    print(f"\nAverage of the {len(rows)} worst questions: {change(before, after)}")
    print(f"Saved {RESULTS_FILE}")
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
