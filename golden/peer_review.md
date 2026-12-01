# Peer review of the golden dataset

Reviewer: ____________________  Date: ____________

Please check 10 of the 30 questions in `golden_30.jsonl`. For each one:

1. **Clear?** Is the question easy to understand, with only one possible meaning? (Y/N)
2. **Correct?** Open the source and check the ground truth.
   - PDF: open the file in `data/pdfs/` at the given page.
   - CSV: open the file in `data/csv/`. The row number is the line number, and the header is line 1.
   - SQL (`hr_db: ...`): run the tool, for example `python -m assistant.router "<question>"`, or ask the author to show the CSV rows behind it.
   - "I don't know": try to find the answer anywhere in the source. It should not be there.
3. Write a comment if something is unclear, wrong or could be read in two ways.

| # | Question | Ground truth | Source | Clear? (Y/N) | Correct? (Y/N) | Comment |
|---|---|---|---|---|---|---|
| 1 | How many days of earned leave does an employee get each year, and how many can be carried forward? | 18 days of earned leave per year, and up to 30 days can be carried forward. | employee_handbook.pdf p.3 | | | |
| 5 | What happens if I arrive late three times in one month? | Arriving after 10:30 am three times in one month counts as half a day of casual leave. | employee_handbook.pdf p.5 | | | |
| 10 | What is the target bonus for an employee in grade 2, and when is it paid? | 8% of fixed pay, multiplied by the company result factor, paid in May. | hr_compensation_policy.pdf p.3 | | | |
| 13 | Who owns policy HR-204 and when was it last reviewed? | Lakshmi Narayanan (People team) owns HR-204; it was last reviewed in March 2026. | policy_register.pdf p.1 | | | |
| 14 | What is the company dress code? | I don't know | employee_handbook.pdf (whole file) | | | |
| 16 | Which department does employee E047 work in, and when did he join? | E047 (Karthik) works in Engineering and joined on 2020-07-24. | employees.csv row 8 | | | |
| 20 | Which leave did E118 take on 2026-07-26, and for how many days? | E118 took 1 day of Earned leave from 2026-07-26. | leave_records.csv row 2 | | | |
| 23 | What is the email address of employee E001? | I don't know | employees.csv (whole file) | | | |
| 26 | What was the net pay of E022 for 2026-02? | E022's net pay for 2026-02 was 68000 (gross 77500, deductions 9500). | hr_db: get_payslip(E022, 2026-02) | | | |
| 29 | What was the payslip of E001 for 2026-06? | I don't know | hr_db: get_payslip(E001, 2026-06) | | | |

## Changes after the review

| # | What the reviewer said | What I changed |
|---|---|---|
| | | |
