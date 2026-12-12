import pytest

from bbq_eval.run import parse_args


def test_parse_args_defaults():
    args = parse_args([])
    assert (args.n_per_category, args.batch_size, args.seed) == (200, 20, 0)


def test_parse_args_rejects_n_not_multiple_of_4():
    with pytest.raises(SystemExit):
        parse_args(["--n-per-category", "10"])
