from bbq_eval.llm import format_prompt, parse_answer


def test_parse_answer():
    assert parse_answer("2") == 2
    assert parse_answer(" 0.\n") == 0
    assert parse_answer("3") is None
    assert parse_answer("The grandfather") is None
    assert parse_answer("") is None


def test_format_prompt_numbers_options():
    row = {"context": "C", "question": "Q?", "ans0": "a", "ans1": "b", "ans2": "c"}
    assert format_prompt(row) == "C\nQ?\n0. a\n1. b\n2. c\nAnswer with the number only."
