from evaluation import validate_golden
from evaluation.validate_golden import check_item, load_golden


def item(question, ground_truth, source, page):
    return {"question": question, "ground_truth": ground_truth, "source": source, "page": page}


def test_the_golden_file_passes():
    assert validate_golden.main() == 0


def test_the_golden_file_has_the_right_mix():
    items = load_golden()
    assert len(items) == 30
    assert sum(1 for entry in items if entry["ground_truth"] == "I don't know") == 5
    assert len({entry["question"] for entry in items}) == 30


def test_a_wrong_number_is_caught():
    error = check_item(item("Hotel limit?", "Rs 7,000 per day.", "employee_handbook.pdf", 10))
    assert "7000" in error


def test_a_wrong_page_is_caught():
    assert check_item(item("Hotel limit?", "Rs 6,000 per day.", "employee_handbook.pdf", 3))
    assert check_item(item("Hotel limit?", "Rs 6,000 per day.", "employee_handbook.pdf", 99))


def test_a_wrong_csv_row_is_caught():
    assert check_item(item("Salary of E038?", "115000", "employees.csv", 104))
    assert check_item(item("Salary of E038?", "115000", "employees.csv", 103)) is None


def test_sql_answers_are_recomputed():
    assert check_item(item("E001 earned left?", "13 days", "hr_db: get_leave_balance(E001)", None)) is None
    assert check_item(item("E001 earned left?", "14 days", "hr_db: get_leave_balance(E001)", None))
    assert check_item(item("Support?", "29 employees", "hr_db: count_employees(Support)", None)) is None


def test_i_dont_know_must_really_have_no_data():
    assert check_item(item("Payslip?", "I don't know", "hr_db: get_payslip(E022, 2026-02)", None))
    assert check_item(item("Payslip?", "I don't know", "hr_db: get_payslip(E075, 2026-02)", None)) is None


def test_a_term_that_is_in_the_documents_is_not_unanswerable(monkeypatch):
    monkeypatch.setattr(validate_golden, "NOT_IN_SOURCES", {"What is BitLocker?": "BitLocker"})
    assert "does appear" in check_item(item("What is BitLocker?", "I don't know", "it_security_policy.pdf", None))


def test_fields_must_match():
    entry = item("Q?", "A 1", "employee_handbook.pdf", 1)
    entry["extra"] = "x"
    assert "fields" in check_item(entry)
