import pytest

from grounded_rag.evaluate import DEFAULT_QUESTIONS, contains_all, load_questions, main


def test_question_set_is_well_formed():
    qs = load_questions(DEFAULT_QUESTIONS)
    assert len(qs) >= 50
    assert len({q.id for q in qs}) == len(qs)
    for q in qs:
        if q.answerable:
            assert q.source and q.must_include


def test_contains_all_normalises_numbers_and_case():
    assert contains_all("The budget is 1500 eur.", ["1,500 EUR"])
    assert not contains_all("The budget is 1500 EUR.", ["2,000 EUR"])
    assert contains_all("up to 3 days", ["three days"])
    assert not contains_all("within 15 minutes", ["5 minutes"])


@pytest.mark.parametrize("store", ["qdrant", "chroma"])
def test_offline_eval_passes_quality_gates(tmp_path, store):
    assert main(["--offline", "--gate", "--store", store, "--out", str(tmp_path)]) == 0
    assert (tmp_path / "report.md").exists()
