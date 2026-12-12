import bbq_eval


def test_main(capsys):
    bbq_eval.main()
    assert "bbq_eval" in capsys.readouterr().out
