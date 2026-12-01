from pathlib import Path

from assistant.config import describe, load_config
from assistant.pipeline import answer_question
from ingestion.ingest import ingest_all
from search.search_baselines import is_hit

RESULTS_FILE = Path("results") / "evaluation" / "pipeline_comparison.md"

QUESTIONS = [
    ("Can I keep my unused vacation days for next year?",
     "Yes, earned leave can be carried forward up to 30 days. Sick and casual leave cannot be carried forward.",
     "employee_handbook.pdf", "up to 30 days"),
    ("What should I do if I fell for a fake email?",
     "Call the IT helpdesk at once and change your password. Report suspicious emails with the Report Phishing button in Outlook.",
     "it_security_policy.pdf", "Report Phishing"),
    ("How much more money do I get when I am promoted?",
     "An extra 10% increase on top of the increase for your performance rating.",
     "hr_compensation_policy.pdf", "Promotions get an extra increase"),
    ("What happens if I keep coming to the office late?",
     "Arriving after 10:30 am three times in one month counts as half a day of casual leave.",
     "employee_handbook.pdf", "after 10:30 am three times"),
    ("Who owns policy IT-117 and what is it about?",
     "Karthik Subramanian (IT Security). It covers passwords of at least 14 characters, multi-factor authentication and account lockout.",
     "policy_register.pdf", "IT-117"),
]


def clean(text):
    return text.replace("|", "/")


def main():
    config = load_config()
    ingest_all(config["chunk_size"])

    rows = []
    for number, (question, expected, source, must_contain) in enumerate(QUESTIONS, start=1):
        for reranker in (False, True):
            settings = dict(config, use_reranker=reranker)
            result = answer_question(question, settings)
            found = is_hit(result["chunks"], source, must_contain)
            rows.append((number, question, expected, reranker, found, result))
            print(f"\nQ{number} | reranker {'on' if reranker else 'off'} | answer chunk retrieved: {'Y' if found else 'N'}")
            print(f"  {question}")
            print(f"  -> {result['answer']}")

    lines = ["# Retrieval pipeline: reranker off vs on", "",
             f"Settings from config.yaml: {describe(config)}, candidates {config['candidates']}, "
             f"bm25_weight {config['bm25_weight']}. Only use_reranker changes between the two runs.", "",
             "Grade each answer by hand against the expected answer: correct / partly correct / wrong.", "",
             "| # | Question | Expected answer | Reranker | Answer chunk in context | Answer | Sources | Quality |",
             "|---|---|---|---|---|---|---|---|"]
    for number, question, expected, reranker, found, result in rows:
        lines.append(
            f"| {number} | {clean(question)} | {clean(expected)} | {'on' if reranker else 'off'} | "
            f"{'Y' if found else 'N'} | {clean(result['answer'])} | {', '.join(result['sources'])} | ? |"
        )
    RESULTS_FILE.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for reranker in (False, True):
        found = sum(1 for row in rows if row[3] == reranker and row[4])
        print(f"\nReranker {'on' if reranker else 'off'}: answer chunk in context for {found}/{len(QUESTIONS)} questions")
    print(f"Saved the table in {RESULTS_FILE}. Replace each ? with correct, partly correct or wrong.")


if __name__ == "__main__":
    main()
