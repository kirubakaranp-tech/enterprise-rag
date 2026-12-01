# How the golden answers were validated

`golden_30.jsonl` has 30 questions: 15 from the PDFs, 8 from the CSV files and 7 for the SQL tools.
5 of them cannot be answered from our data, so their ground truth is `I don't know`
(2 PDF, 1 CSV, 2 SQL).

## What each field means

| Field | PDF | CSV | SQL |
|---|---|---|---|
| `source` | the PDF file name | the CSV file name | the tool call, like `hr_db: get_payslip(E022, 2026-02)` |
| `page` | the page number printed on the page | the row number in the file (the header is row 1), the same as the `row` saved at ingestion | `null`, a database has no pages |

A question that cannot be answered has `page: null`, because there is no page with the answer.

## 1. Every answer was written from the source

I wrote each answer while reading the source page or CSV row, and kept the source's own numbers
and words, for example "Rs 6,000", "after 10:30 am three times in one month" and "2020-07-24".
I did not use the chatbot's answers to build the ground truth.

## 2. A script checks every answer against its source

`python -m evaluation.validate_golden` checks all 30 lines:

- Each line has exactly the fields `question`, `ground_truth`, `source` and `page`. The mix is
  15 PDF + 8 CSV + 7 SQL, with 5 `I don't know`.
- **PDF and CSV:** the script opens the given page or row. Every number, date and code in the answer
  (for example 18, 30, 10:30, E047, 2020-07-24) must appear on that page or row. A wrong page or a
  wrong number fails.
- **SQL:** the script works out the tool result again from the CSV files, with the same rules as
  `database/setup_db.py`:
  - total leave 18 / 10 / 6, minus the days used (never below 0)
  - deductions are 12% of gross plus 200
  - payslips exist only for 2026-01 to 2026-03

  Every number in the answer must be in that result.
- **I don't know:** for SQL, the tool must return no data (no employee E999, no payslip for June).
  For PDF and CSV, the missing topic ("dress code", "night shift", "email") must not appear
  anywhere in those files.

Result:

```
30 questions | PDF 15, CSV 8, SQL 7 | not answerable: 5
Verified in the source: 30/30
```

`tests/test_golden.py` proves that the script really catches mistakes: a wrong amount, a wrong
page, a wrong CSV row, a wrong leave balance, and an "I don't know" for data that does exist all fail.

## 3. Harder questions on purpose

- **Night shift allowance:** the handbook talks about other allowances (home office, house rent),
  so the retriever will find similar chunks, but none of them answers the question.
- **E097's casual leave:** E097 used 8 casual days but only 6 are allowed, so the balance is 0, not -2.
- **E001's payslip for 2026-06:** the database only has payslips for January to March.
- **Reworded questions:** for example "arrive late" for the "late arrival" rule.

## 4. Peer review

A colleague reviewed 10 of the 30 questions (5 PDF, 3 CSV, 2 SQL, including 3 `I don't know`) for
clarity and correctness, using `peer_review.md`. Their comments and my changes are in that file.
After every change, `python -m evaluation.validate_golden` was run again and still showed 30/30.
