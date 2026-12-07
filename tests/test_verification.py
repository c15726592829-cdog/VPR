import pytest

from vpr.verification import boxed_answer, verify_answer


@pytest.mark.parametrize(("text", "truth", "status"), [
    (r"calculation: 9. \boxed{+1,250.00}", "1250", "correct"),
    (r"\boxed{\frac{3}{6}}", "0.5", "correct"),
    (r"\boxed{3/0}", "3", "answer_unparseable"),
    (r"\boxed{12,34}", "1234", "answer_unparseable"),
    (r"\boxed{3} but \boxed{4}", "3", "incorrect"),
    (r"\boxed{3} but \boxed{4", "3", "answer_missing"),
    (r"\boxed{3 apples}", "3", "answer_unparseable"),
    ("Reasoning mentions 3, no terminal answer.", "3", "answer_missing"),
    (r"\boxed{3}", "", "gold_unparseable"),
])
def test_gsm8k_verifier(text, truth, status):
    result = verify_answer("gsm8k", text, truth)
    assert result.verification_status == status
    assert result.correct == (status == "correct")


def test_nested_and_escaped_latex_braces():
    assert boxed_answer(r"\boxed{\frac{1}{\sqrt{2}}}") == r"\frac{1}{\sqrt{2}}"
    assert boxed_answer(r"\boxed{\{1,2\}}") == r"\{1,2\}"


def test_math_symbolic_equivalence_and_wrong_answer():
    assert verify_answer("math", r"\boxed{\frac{2}{4}}", r"\frac{1}{2}", timeout=None).correct
    assert verify_answer("math", r"\boxed{\frac{2}{3}}", r"\frac{1}{2}", timeout=None).verification_status == "incorrect"
    assert verify_answer("math", r"\boxed{\nonsense{2}}", "1", timeout=None).verification_status == "answer_unparseable"
