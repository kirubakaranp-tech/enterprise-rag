import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from evaluation import failure_analysis, run_variants
from reporting import experiment_log

REPORT_FILE = Path("results") / "report" / "client_report.pdf"
CHART_FILE = Path("results") / "report" / "client_chart.png"
NOTES_FILE = Path("results") / "report" / "client_presentation_notes.md"
QUESTIONS_PER_COST = 1000
PLAIN_NAMES = {
    "A": "Basic: searches by meaning only, small passages",
    "B": "Combined: searches by keywords and by meaning, larger passages",
    "C": "Combined + double check: like B, then a second model re-orders the results",
}
PLAIN_METRICS = {
    "faithfulness": "Backed by documents",
    "answer_relevancy": "On topic",
    "context_precision": "Right passages first",
    "context_recall": "Nothing missing",
}
INK = colors.HexColor("#1f1f1f")
MUTED = colors.HexColor("#555555")
LINE = colors.HexColor("#d9d9d9")
HEADER = colors.HexColor("#f2f2f2")


def out_of_ten(value):
    return f"about {round(value * 10)} out of 10"


def trust_opening(faithfulness):
    if faithfulness >= 0.85:
        return "Mostly, and it shows its work."
    if faithfulness >= 0.7:
        return "Partly. It shows its work, but answers still need checking."
    return "Not on its own yet. It shows its work, but too many answers are not fully backed by the documents."


def recommendation(faithfulness):
    if faithfulness >= 0.8:
        return "We recommend a supervised pilot with the HR team after one must-have fix (see page 2)."
    return "We recommend more improvement and a new test before a pilot (see next steps on page 2)."


def money_text(value):
    if value < 0.01:
        return "less than $0.01"
    return f"about ${value:.2f}"


def per_thousand(summary):
    if summary["answer_cost"] is None:
        return None
    return summary["answer_cost"] / len(failure_analysis.load_golden()) * QUESTIONS_PER_COST


def gather():
    finished = failure_analysis.finished_variants()
    if not finished:
        return None
    best = run_variants.pick_best(finished)
    failure = None
    if failure_analysis.DATA_FILE.exists():
        data = json.loads(failure_analysis.DATA_FILE.read_text(encoding="utf-8"))
        rows = data["rows"]
        failure = {
            "count": len(rows),
            "before": failure_analysis.average([failure_analysis.question_score(row["before"]) for row in rows]),
            "after": failure_analysis.average([failure_analysis.question_score(row["after"]) for row in rows]),
        }
    reranker = experiment_log.find(r"Hybrid: (\d+)/(\d+) \| Hybrid \+ rerank: (\d+)/\d+", experiment_log.RERANK_FILE)
    baseline = experiment_log.find(r"BM25: (\d+)/(\d+) \| Vector: (\d+)/\d+", experiment_log.RETRIEVAL_FILE)
    return {"variants": finished, "best": best, "summary": finished[best], "failure": failure,
            "questions": len(failure_analysis.load_golden()),
            "reranker": reranker.groups() if reranker else None,
            "baseline": baseline.groups() if baseline else None}


def make_chart(facts):
    variants = facts["variants"]
    metrics = list(PLAIN_METRICS)
    width = 0.8 / len(variants)
    figure, axis = plt.subplots(figsize=(8, 3.3), dpi=200)
    for index, name in enumerate(variants):
        positions = [number + (index - (len(variants) - 1) / 2) * width for number in range(len(metrics))]
        values = [variants[name]["metrics"][metric] or 0 for metric in metrics]
        bars = axis.bar(positions, values, width - 0.02, color=run_variants.COLORS.get(name, "#6a4ce2"),
                        label=f"Set-up {name}" + (" (recommended)" if name == facts["best"] else ""))
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.2f}",
                      ha="center", va="bottom", fontsize=7, color="#333333")
    axis.set_xticks(range(len(metrics)), [PLAIN_METRICS[metric] for metric in metrics], fontsize=9)
    axis.set_ylim(0, 1.12)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1 (best)"], fontsize=8)
    axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    axis.set_axisbelow(True)
    for side in ("top", "right", "left"):
        axis.spines[side].set_visible(False)
    axis.spines["bottom"].set_color("#bbbbbb")
    axis.tick_params(colors="#555555", length=0)
    axis.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=len(variants))
    figure.tight_layout()
    CHART_FILE.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(CHART_FILE)
    plt.close(figure)


def styles():
    body = ParagraphStyle("body", fontName="Helvetica", fontSize=11, leading=14.5, textColor=INK, spaceAfter=5)
    return {
        "title": ParagraphStyle("title", parent=body, fontName="Helvetica-Bold", fontSize=18, leading=22, spaceAfter=2),
        "subtitle": ParagraphStyle("subtitle", parent=body, textColor=MUTED, spaceAfter=8),
        "heading": ParagraphStyle("heading", parent=body, fontName="Helvetica-Bold", fontSize=12.5, leading=16,
                                  spaceBefore=6, spaceAfter=3),
        "body": body,
        "cell": ParagraphStyle("cell", parent=body, fontSize=10, leading=12.5, spaceAfter=0, alignment=TA_LEFT),
        "caption": ParagraphStyle("caption", parent=body, fontSize=9.5, leading=12, textColor=MUTED),
    }


def bullets(items, style):
    return ListFlowable([ListItem(Paragraph(item, style), leftIndent=12) for item in items],
                        bulletType="bullet", start="•", leftIndent=12, bulletFontSize=9)


def table(rows, style, widths):
    data = [[Paragraph(str(value), style) for value in row] for row in rows]
    result = Table(data, colWidths=widths, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER),
        ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return result


def page_one(facts, style):
    best, summary = facts["best"], facts["summary"]
    metrics = summary["metrics"]
    cost = per_thousand(summary)
    cost_text = f", at {money_text(cost)} per {QUESTIONS_PER_COST:,} questions" if cost is not None else ""
    story = [
        Paragraph("HR Assistant: test results and recommendation", style["title"]),
        Paragraph(f"Prepared for Northwind Software, {date.today():%d %B %Y}", style["subtitle"]),
        Paragraph("Summary", style["heading"]),
        Paragraph("The HR assistant answers employee questions from the company's HR policies and HR records. "
                  f"We tested three set-ups on {facts['questions']} questions with known, checked answers. "
                  f"With the set-up we recommend (set-up {best}):", style["body"]),
        bullets([
            f"<b>{out_of_ten(metrics['faithfulness'])}</b> answers are fully supported by company documents.",
            f"It said \"I don't know\" for <b>{summary['said_i_dont_know']} of {summary['not_answerable']}</b> "
            "questions that the documents cannot answer, instead of guessing.",
            f"An answer takes about <b>{summary['median_seconds']:.1f} seconds</b>{cost_text}.",
        ], style["body"]),
        Paragraph(recommendation(metrics["faithfulness"]), style["body"]),
        Paragraph("What we measured, in plain words", style["heading"]),
        table([
            ["Measure", "What it means", f"Set-up {best}"],
            ["Backed by documents", "Every statement in the answer can be found in the company documents it used.",
             f"{metrics['faithfulness']:.2f}: {out_of_ten(metrics['faithfulness'])}"],
            ["On topic", "The answer addresses the question that was asked.",
             f"{metrics['answer_relevancy']:.2f}: {out_of_ten(metrics['answer_relevancy'])}"],
            ["Right passages first", "Of the passages it reads before answering, the useful ones are found and put on top.",
             f"{metrics['context_precision']:.2f}"],
            ["Nothing missing", "The passages it reads contain every fact needed for a complete answer.",
             f"{metrics['context_recall']:.2f}: {out_of_ten(metrics['context_recall'])}"],
        ], style["cell"], [3.6 * cm, 8.6 * cm, 4.8 * cm]),
        Spacer(1, 6),
        Paragraph("Retrieval precision in simple words", style["heading"]),
        Paragraph("Before answering, the assistant fetches a few passages from the documents, like a librarian "
                  "bringing books to your desk. <b>Retrieval precision</b> tells us how many of those passages are "
                  "the right ones and whether the best one is on top. Fewer wrong passages means less to confuse "
                  "the assistant, and fewer wrong answers.", style["body"]),
    ]
    steps = [f"set-up {name}: {variants['metrics']['context_precision']:.2f} ({out_of_ten(variants['metrics']['context_precision'])} useful)"
             for name, variants in facts["variants"].items() if variants["metrics"]["context_precision"] is not None]
    story.append(Paragraph("Across the three set-ups: " + "; ".join(steps) + ".", style["body"]))
    story.append(KeepTogether([
        Image(str(CHART_FILE), width=17 * cm, height=17 * cm * 3.3 / 8),
        Paragraph("Scores of the three set-ups on the same questions (1 is best). Every bar is labelled with its value.",
                  style["caption"]),
    ]))
    return story


def page_two(facts, style):
    best, summary = facts["best"], facts["summary"]
    metrics = summary["metrics"]
    scores = {name: run_variants.quality(value) for name, value in facts["variants"].items()}
    others = ", ".join(f"{name} {value:.2f}" for name, value in scores.items() if name != best)
    cost = per_thousand(summary)
    story = [
        Paragraph("Recommended configuration", style["heading"]),
        Paragraph(f"<b>Set-up {best}</b>: {PLAIN_NAMES.get(best, run_variants.VARIANTS[best]['label'])}. "
                  f"It had the best average score, {scores[best]:.2f} (others: {others}), and answers in about "
                  f"{summary['median_seconds']:.1f} seconds"
                  + (f" for {money_text(cost)} per {QUESTIONS_PER_COST:,} questions." if cost is not None else "."),
                  style["body"]),
    ]
    if facts["baseline"] and facts["reranker"]:
        bm25, total, vector = facts["baseline"]
        hybrid, _, reranked = facts["reranker"]
        story += [
            Paragraph("How it improved during the project", style["heading"]),
            Paragraph(f"On {total} search test questions, the right passage was among the first 3 for {bm25} of {total} "
                      f"questions with keyword search and {vector} of {total} with meaning search. Combining both gave "
                      f"{hybrid} of {total}, and the double check raised it to <b>{reranked} of {total}</b>.", style["body"]),
        ]
    story += [
        Paragraph("Can we trust it?", style["heading"]),
        Paragraph(f"{trust_opening(metrics['faithfulness'])} In testing, {out_of_ten(metrics['faithfulness'])} answers were fully "
                  "backed by company documents. Every answer lists its sources (document and page, or the HR "
                  "database), so anyone can check it in seconds. It may only use company documents and says "
                  "\"I don't know\" otherwise. Employee records are read through a read-only connection, so it can "
                  "never change them. For decisions about pay or leave, the HR system stays the final authority.",
                  style["body"]),
        Paragraph("What if it is wrong?", style["heading"]),
        bullets([
            "The employee sees the sources, so a wrong answer is easy to spot and check.",
            "We propose a \"report a wrong answer\" button. HR reviews each report, and every confirmed mistake becomes "
            "a new test question, so the same mistake is caught before the next release.",
            ("We can find and fix weak answers: targeted fixes raised the "
             f"{facts['failure']['count']} weakest test answers from an average of {facts['failure']['before']:.2f} "
             f"to {facts['failure']['after']:.2f}." if facts["failure"] else
             "We have a method to find and fix weak answers, and the test is re-run after every change."),
        ], style["body"]),
        Paragraph("Known limitations", style["heading"]),
        bullets([
            f"Tested on {facts['questions']} questions with sample company documents; real questions will be more varied.",
            "The scores come from an AI judge, which can be wrong, so a sample should be checked by a person.",
            "Today anyone can ask about any employee's leave or pay. A login with permission checks is needed first.",
            "English only, and limited to the HR documents and records that were loaded.",
        ], style["body"]),
        Paragraph("Next steps", style["heading"]),
        bullets([
            "Add login so each employee can only see their own records (must-have before the pilot).",
            "Pilot with the HR team for 2 to 4 weeks with the \"report a wrong answer\" button.",
            "Grow the test set to 100+ real questions and re-test after every change.",
            "Move to a paid plan for steady speed and higher daily limits.",
        ], style["body"]),
    ]
    return story


def write_notes(facts):
    best, summary = facts["best"], facts["summary"]
    metrics = summary["metrics"]
    lines = [
        "# 5-minute presentation notes", "",
        "| Time | Say |", "|---|---|",
        "| 0:00 - 0:30 | We built an HR assistant that answers employee questions from your HR policies and records. "
        f"We tested 3 set-ups on {facts['questions']} questions where we already knew the right answer. |",
        f"| 0:30 - 1:30 | The headline: with the set-up we recommend, {out_of_ten(metrics['faithfulness'])} answers are "
        "fully backed by your documents, and when the answer is not in the documents it says \"I don't know\" "
        f"({summary['said_i_dont_know']} of {summary['not_answerable']} times). |",
        "| 1:30 - 2:30 | Show the chart. Explain retrieval precision with the librarian: how many of the books brought "
        "to your desk are the right ones. Point at how it improves from set-up A to the recommended set-up. |",
        f"| 2:30 - 3:15 | Recommendation: set-up {best}. Best scores for about {summary['median_seconds']:.1f} seconds "
        "per answer and a very low cost per question. |",
        "| 3:15 - 4:15 | Trust and mistakes: it shows its sources, may only use your documents, cannot change records, "
        "HR stays the final authority, and every reported mistake becomes a new test question. |",
        "| 4:15 - 5:00 | Limitations and next steps: login before the pilot, then a 2 to 4 week pilot with HR. "
        "Ask: can we start the pilot? |", "",
        "## If the client asks", "",
        f"**Can we trust it?** {trust_opening(metrics['faithfulness'])} {out_of_ten(metrics['faithfulness']).capitalize()} answers were fully "
        "backed by your documents, every answer shows where it came from, and it says \"I don't know\" instead of "
        "guessing. For pay and leave decisions, HR stays the final authority.", "",
        "**What if it is wrong?** The employee sees the source and can check it in seconds. A \"report a wrong answer\" "
        "button sends it to HR, the mistake becomes a new test question, and the test runs again before every update.",
    ]
    NOTES_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    facts = gather()
    if facts is None:
        print("No finished variant yet. Run python -m evaluation.run_variants first.")
        return None
    make_chart(facts)
    style = styles()
    document = SimpleDocTemplate(str(REPORT_FILE), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                                 topMargin=1.8 * cm, bottomMargin=1.8 * cm,
                                 title="HR Assistant: test results and recommendation", author="Northwind Software")
    document.build(page_one(facts, style) + [PageBreak()] + page_two(facts, style))
    write_notes(facts)
    print(f"Recommended: set-up {facts['best']}")
    print(f"Saved {REPORT_FILE}, {CHART_FILE} and {NOTES_FILE}")
    return facts


if __name__ == "__main__":
    main()
