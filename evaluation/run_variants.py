import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from openai import RateLimitError

from assistant import llm
from assistant.config import check_config, load_config
from assistant.pipeline import answer_question
from evaluation import ragas_eval
from evaluation.validate_golden import load_golden
from ingestion.ingest import ingest_all

VARIANTS = {
    "A": {"label": "chunk 256 + vector only",
          "chunk_size": 256, "use_bm25": False, "use_vector": True, "use_reranker": False},
    "B": {"label": "chunk 512 + hybrid",
          "chunk_size": 512, "use_bm25": True, "use_vector": True, "use_reranker": False},
    "C": {"label": "chunk 512 + hybrid + reranker",
          "chunk_size": 512, "use_bm25": True, "use_vector": True, "use_reranker": True},
}
PRICES = {
    "openai/gpt-oss-120b": (0.15, 0.60),
    "openai/gpt-oss-20b": (0.075, 0.30),
}
METRIC_NAMES = {
    "faithfulness": "Faith",
    "answer_relevancy": "Relevancy",
    "context_precision": "Ctx-Prec",
    "context_recall": "Ctx-Recall",
}
COLORS = {"A": "#257de0", "B": "#f47230", "C": "#00b894"}
VARIANTS_FOLDER = Path("results") / "evaluation" / "variants"
REPORT_FILE = Path("results") / "evaluation" / "variants_comparison.md"
CHART_FILE = Path("results") / "evaluation" / "variants_chart.png"


def settings_for(name):
    changes = {key: value for key, value in VARIANTS[name].items() if key != "label"}
    settings = dict(load_config(), **changes)
    check_config(settings)
    return settings


def state_file(name):
    return VARIANTS_FOLDER / f"{name}.json"


def load_state(name):
    if state_file(name).exists():
        return json.loads(state_file(name).read_text(encoding="utf-8"))
    return {"variant": name, "label": VARIANTS[name]["label"], "answers": [], "scores": [],
            "judge_tokens": {"prompt_tokens": 0, "completion_tokens": 0}}


def save_state(state):
    VARIANTS_FOLDER.mkdir(parents=True, exist_ok=True)
    state_file(state["variant"]).write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")


def answer_all(state, settings, items):
    if len(state["answers"]) == len(items):
        return
    ingest_all(settings["chunk_size"])
    for number in range(len(state["answers"]), len(items)):
        item = items[number]
        before = dict(llm.usage)
        start = time.perf_counter()
        result = answer_question(item["question"], settings, use_sql_tools=True)
        state["answers"].append({
            "question": item["question"],
            "answer": result["answer"],
            "contexts": result["contexts"],
            "ground_truth": item["ground_truth"],
            "seconds": time.perf_counter() - start,
            "retrieval_seconds": result["retrieval_seconds"],
            "prompt_tokens": llm.usage["prompt_tokens"] - before["prompt_tokens"],
            "completion_tokens": llm.usage["completion_tokens"] - before["completion_tokens"],
        })
        save_state(state)
        print(f"  [{number + 1}/{len(items)}] {state['answers'][-1]['seconds']:.1f} s | {result['answer']}")


async def score_all(state, metrics):
    for number in range(len(state["scores"]), len(state["answers"])):
        row = state["answers"][number]
        before = dict(ragas_eval.judge_usage)
        if ragas_eval.is_no_answer(row["ground_truth"]):
            result = {"no_answer_expected": True, "said_i_dont_know": ragas_eval.is_no_answer(row["answer"])}
        else:
            result = await ragas_eval.score_row(metrics, row)
        for key in ("prompt_tokens", "completion_tokens"):
            state["judge_tokens"][key] += ragas_eval.judge_usage[key] - before[key]
        state["scores"].append(result)
        save_state(state)
        if result.get("no_answer_expected"):
            shown = f"not answerable -> said I don't know: {'Y' if result['said_i_dont_know'] else 'N'}"
        else:
            shown = " | ".join(f"{short}: {ragas_eval.show(result[name])}" for name, short in METRIC_NAMES.items())
        print(f"  [{number + 1}/{len(state['answers'])}] {shown}")


def run_variant(name, items, judge=None, embeddings=None):
    settings = settings_for(name)
    state = load_state(name)
    print(f"\nVariant {name}: {VARIANTS[name]['label']}")

    print("Answering the golden questions ...")
    answer_all(state, settings, items)

    if len(state["scores"]) < len(state["answers"]):
        print(f"Scoring with RAGAS (judge: {ragas_eval.JUDGE_MODEL}) ...")
        judge = judge or ragas_eval.make_judge()
        embeddings = embeddings or ragas_eval.HuggingFaceEmbeddings(model=ragas_eval.EMBEDDING_MODEL)
        asyncio.run(score_all(state, ragas_eval.make_metrics(judge, embeddings)))
    return state


def cost(tokens, model):
    if model not in PRICES:
        return None
    input_price, output_price = PRICES[model]
    return (tokens["prompt_tokens"] * input_price + tokens["completion_tokens"] * output_price) / 1_000_000


def summarize(state):
    scored = [score for score in state["scores"] if not score.get("no_answer_expected")]
    no_answer = [score for score in state["scores"] if score.get("no_answer_expected")]
    answer_tokens = {
        "prompt_tokens": sum(row["prompt_tokens"] for row in state["answers"]),
        "completion_tokens": sum(row["completion_tokens"] for row in state["answers"]),
    }
    return {
        "metrics": {name: ragas_eval.average(scored, name) for name in METRIC_NAMES},
        "said_i_dont_know": sum(1 for score in no_answer if score["said_i_dont_know"]),
        "not_answerable": len(no_answer),
        "median_seconds": statistics.median(row["seconds"] for row in state["answers"]),
        "retrieval_ms": 1000 * statistics.mean(row["retrieval_seconds"] for row in state["answers"]),
        "answer_tokens": answer_tokens,
        "answer_cost": cost(answer_tokens, llm.MODEL),
        "judge_tokens": state["judge_tokens"],
        "judge_cost": cost(state["judge_tokens"], ragas_eval.JUDGE_MODEL),
    }


def quality(summary):
    values = [value for value in summary["metrics"].values() if value is not None]
    return sum(values) / len(values) if values else 0.0


def pick_best(summaries):
    return max(summaries, key=lambda name: (round(quality(summaries[name]), 2), -summaries[name]["median_seconds"]))


def money(value):
    return "n/a" if value is None else f"${value:.4f}"


def tokens(counts):
    return f"{counts['prompt_tokens'] + counts['completion_tokens']:,}"


def make_chart(summaries):
    names = list(summaries)
    metrics = list(METRIC_NAMES)
    width = 0.8 / len(names)
    figure, axis = plt.subplots(figsize=(9, 4.8), dpi=150)
    for index, name in enumerate(names):
        positions = [number + (index - (len(names) - 1) / 2) * width for number in range(len(metrics))]
        values = [summaries[name]["metrics"][metric] or 0 for metric in metrics]
        bars = axis.bar(positions, values, width - 0.02, color=COLORS.get(name, "#6a4ce2"),
                        label=f"{name}: {VARIANTS[name]['label']}")
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}",
                      ha="center", va="bottom", fontsize=8, color="#333333")
    axis.set_xticks(range(len(metrics)), [METRIC_NAMES[metric] for metric in metrics])
    axis.set_ylim(0, 1.1)
    axis.set_ylabel("RAGAS score (0 to 1)", color="#555555")
    axis.set_title("RAGAS scores of the 3 variants on the 30 golden questions", loc="left", fontsize=11)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#bbbbbb")
    axis.tick_params(colors="#555555", length=0)
    axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=len(names))
    figure.tight_layout()
    CHART_FILE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(CHART_FILE)
    plt.close(figure)


def write_report(summaries, total_questions):
    best = pick_best(summaries)
    lines = ["# Configuration variants", "",
             f"All variants answer the same {total_questions} golden questions with the same LLM ({llm.MODEL}),",
             f"the same judge ({ragas_eval.JUDGE_MODEL}), top_k 3 and 20 candidates. Only the settings below change.", "",
             "| Variant | Settings | Faith | Relevancy | Ctx-Prec | Ctx-Recall | I don't know | Time | Retrieval | Answer tokens | Cost / run |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, summary in summaries.items():
        metrics = " | ".join(ragas_eval.show(summary["metrics"][metric]) for metric in METRIC_NAMES)
        lines.append(
            f"| {name} | {VARIANTS[name]['label']} | {metrics} | "
            f"{summary['said_i_dont_know']}/{summary['not_answerable']} | {summary['median_seconds']:.1f} s | "
            f"{summary['retrieval_ms']:.0f} ms | {tokens(summary['answer_tokens'])} | {money(summary['answer_cost'])} |")
    lines += ["",
              "- Metrics: averages over the answerable questions. I don't know: correct answers to the questions that cannot be answered.",
              "- Time: median seconds per question for the whole answer (retrieval, reranking, LLM and SQL tools).",
              "  Retrieval: average time to find the chunks, including the reranker.",
              "- Cost / run: the answer tokens of all 30 questions at Groq's paid prices. On the free plan it costs nothing.", "",
              "| Variant | Judge tokens | Evaluation cost |", "|---|---|---|"]
    for name, summary in summaries.items():
        lines.append(f"| {name} | {tokens(summary['judge_tokens'])} | {money(summary['judge_cost'])} |")
    lines += ["", "Judge calls that were already in `.ragas_cache` cost no tokens, so the evaluation cost depends on the order of the runs.", "",
              f"![RAGAS scores of the 3 variants]({CHART_FILE.name})", "",
              f"Highest average of the 4 metrics: **{best}** ({quality(summaries[best]):.2f})."]
    REPORT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return best


def report(total_questions):
    summaries = {}
    for name in VARIANTS:
        state = load_state(name)
        if state["answers"] and len(state["scores"]) == len(state["answers"]) == total_questions:
            summaries[name] = summarize(state)
        else:
            print(f"Variant {name} is not finished yet ({len(state['scores'])}/{total_questions} scored)")
    if not summaries:
        return None

    print()
    print("Variant | Faith | Relevancy | Ctx-Prec | Ctx-Recall | Time")
    for name, summary in summaries.items():
        metrics = " | ".join(ragas_eval.show(summary["metrics"][metric]) for metric in METRIC_NAMES)
        print(f"{name} | {metrics} | {summary['median_seconds']:.1f} s")
    print()
    for name, summary in summaries.items():
        print(f"{name}: answer tokens {tokens(summary['answer_tokens'])} ({money(summary['answer_cost'])}), "
              f"judge tokens {tokens(summary['judge_tokens'])} ({money(summary['judge_cost'])})")

    make_chart(summaries)
    best = write_report(summaries, total_questions)
    print(f"\nHighest average of the 4 metrics: {best}")
    print(f"Saved {REPORT_FILE} and {CHART_FILE}")
    return summaries


def main(arguments):
    items = load_golden()
    if arguments == ["report"]:
        return report(len(items))

    names = [name.upper() for name in arguments] or list(VARIANTS)
    unknown = [name for name in names if name not in VARIANTS]
    if unknown:
        print(f"Unknown variant(s): {', '.join(unknown)}. Use {', '.join(VARIANTS)} or report.")
        return None

    try:
        for name in names:
            run_variant(name, items)
    except (ragas_eval.DailyLimitReached, RateLimitError) as error:
        print(f"\nStopped by Groq's rate limit:\n{error}")
        print("Everything finished so far is saved in results/evaluation/variants/.")
        print("Run the same command again later (tomorrow if the message says 'per day') and it continues where it stopped.")
        return None
    return report(len(items))


if __name__ == "__main__":
    main(sys.argv[1:])
