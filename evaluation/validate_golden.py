import json
import re
from pathlib import Path

import pandas as pd

from ingestion.pdf_loader import load_pdf

GOLDEN_FILE = Path("golden") / "golden_30.jsonl"
PDF_FOLDER = Path("data") / "pdfs"
CSV_FOLDER = Path("data") / "csv"
FIELDS = ["question", "ground_truth", "source", "page"]
EXPECTED_COUNTS = {"pdf": 15, "csv": 8, "sql": 7}
UNANSWERABLE = 5
NOT_IN_SOURCES = {
    "What is the company dress code?": "dress code",
    "How much is the night shift allowance?": "night shift",
    "What is the email address of employee E001?": "email",
}
LEAVE_DAYS = {"Earned": 18, "Sick": 10, "Casual": 6}
MONTHS = ["2026-01", "2026-02", "2026-03"]


def load_golden(path=GOLDEN_FILE):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def source_type(item):
    if item["source"].startswith("hr_db:"):
        return "sql"
    return Path(item["source"]).suffix.lstrip(".")


def numbers_in(text):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.findall(r"\d+(?:[-:]\d+)*", text)


def contains_number(text, number):
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    return re.search(rf"(?<!\d){re.escape(number)}(?!\d)", text) is not None


def pdf_page_text(name, page):
    for item in load_pdf(PDF_FOLDER / name):
        if item["page"] == page:
            return item["text"]
    return None


def csv_row_text(name, row):
    lines = (CSV_FOLDER / name).read_text(encoding="utf-8").splitlines()
    if 2 <= row <= len(lines):
        return ", ".join(lines[row - 1].split(","))
    return None


def all_text(kind):
    if kind == "pdf":
        return " ".join(page["text"] for path in sorted(PDF_FOLDER.glob("*.pdf")) for page in load_pdf(path))
    return " ".join(path.read_text(encoding="utf-8") for path in sorted(CSV_FOLDER.glob("*.csv")))


def run_sql_tool(source):
    match = re.fullmatch(r"hr_db: (\w+)\((.*)\)", source)
    if match is None:
        return None
    name = match.group(1)
    arguments = [value.strip() for value in match.group(2).split(",")]
    employees = pd.read_csv(CSV_FOLDER / "employees.csv")
    leave_records = pd.read_csv(CSV_FOLDER / "leave_records.csv")

    if name == "count_employees":
        count = int((employees["department"] == arguments[0]).sum())
        return f"{arguments[0]} {count}"

    employee = employees[employees["employee_id"] == arguments[0]]
    if employee.empty:
        return None

    if name == "get_leave_balance":
        used = leave_records[leave_records["employee_id"] == arguments[0]].groupby("leave_type")["days"].sum()
        parts = [arguments[0]]
        for leave_type, total in LEAVE_DAYS.items():
            used_days = min(int(used.get(leave_type, 0)), total)
            parts.append(f"{leave_type} total {total} used {used_days} left {total - used_days}")
        return ", ".join(parts)

    if name == "get_payslip":
        salary = employee["salary"].iloc[0]
        if arguments[1] not in MONTHS or pd.isna(salary):
            return None
        gross = int(salary)
        deductions = round(gross * 0.12) + 200
        return f"{arguments[0]} {arguments[1]} gross {gross} deductions {deductions} net {gross - deductions}"
    return None


def check_item(item):
    if list(item) != FIELDS:
        return f"fields must be exactly {FIELDS}"
    kind = source_type(item)
    if kind not in EXPECTED_COUNTS:
        return f"unknown source {item['source']}"
    unanswerable = item["ground_truth"] == "I don't know"

    if kind == "sql":
        result = run_sql_tool(item["source"])
        if item["page"] is not None:
            return "SQL questions have no page, use null"
        if unanswerable:
            return None if result is None else f"the tool does return data: {result}"
        if result is None:
            return "the tool returns no data, the answer should be I don't know"
        evidence = result
    elif unanswerable:
        term = NOT_IN_SOURCES.get(item["question"])
        if term is None:
            return "add the missing term of this question to NOT_IN_SOURCES"
        if item["page"] is not None:
            return "a question that cannot be answered has no page, use null"
        if re.search(rf"\b{term}\b", all_text(kind), re.IGNORECASE):
            return f"'{term}' does appear in the {kind.upper()} files"
        return None
    else:
        if not isinstance(item["page"], int):
            return "page must be a number"
        if kind == "pdf":
            evidence = pdf_page_text(item["source"], item["page"])
        else:
            evidence = csv_row_text(item["source"], item["page"])
        if evidence is None:
            return f"{item['source']} has no page or row {item['page']}"

    numbers = numbers_in(item["ground_truth"])
    if not numbers:
        return "the answer has no number, date or code that can be checked"
    missing = [number for number in numbers if not contains_number(evidence, number)]
    if missing:
        return f"not found in the source: {', '.join(missing)}"
    return None


def describe_source(item):
    kind = source_type(item)
    if kind in ("pdf", "csv") and item["page"] is None:
        return f"{item['source']} (no answer in this source)"
    if kind == "pdf":
        return f"{item['source']} p.{item['page']}"
    if kind == "csv":
        return f"{item['source']} row {item['page']}"
    return item["source"]


def main():
    items = load_golden()
    counts = {kind: 0 for kind in EXPECTED_COUNTS}
    problems = 0

    for number, item in enumerate(items, start=1):
        error = check_item(item)
        if error:
            problems += 1
            print(f"FAIL {number:2} | {item.get('question')}")
            print(f"        {error}")
            continue
        counts[source_type(item)] += 1
        print(f"OK   {number:2} | {describe_source(item)} | {item['question']}")

    unanswerable = sum(1 for item in items if item.get("ground_truth") == "I don't know")
    print()
    print(f"{len(items)} questions | PDF {counts['pdf']}, CSV {counts['csv']}, SQL {counts['sql']} | not answerable: {unanswerable}")
    if len(items) != 30 or counts != EXPECTED_COUNTS or unanswerable != UNANSWERABLE:
        problems += 1
        print(f"Expected 30 questions: PDF 15, CSV 8, SQL 7, with {UNANSWERABLE} not answerable")
    if problems:
        print(f"Problems found: {problems}")
    else:
        print(f"Verified in the source: {len(items)}/{len(items)}")
    return problems


if __name__ == "__main__":
    raise SystemExit(1 if main() else 0)
