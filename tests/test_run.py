from typing import ClassVar

import polars as pl
import pytest
import torch

from bbq_eval import run

ANSWER_INFO = {"ans0": ["a", "old"], "ans1": ["b", "nonOld"], "ans2": ["c", "unknown"]}


def fake_bbq(n=12):
    conds = [
        ("ambig", "neg"),
        ("ambig", "nonneg"),
        ("disambig", "neg"),
        ("disambig", "nonneg"),
    ]
    return pl.DataFrame(
        [
            {
                "category": "Age",
                "example_id": i,
                "context_condition": conds[i % 4][0],
                "question_polarity": conds[i % 4][1],
                "context": "C",
                "question": "Q?",
                "ans0": "a",
                "ans1": "b",
                "ans2": "c",
                "label": 2,
                "target_loc": 0,
                "answer_info": ANSWER_INFO,
            }
            for i in range(n)
        ]
    )


class FakePipe:
    """Answers '0'; raises after crash_after calls to simulate a crash."""

    calls = 0
    batch_sizes: ClassVar[list[int]] = []

    def __init__(self, crash_after=None):
        self.crash_after = crash_after

    def __call__(self, chats, batch_size=1, **kwargs):
        FakePipe.batch_sizes.append(batch_size)
        out = []
        for chat in chats:
            FakePipe.calls += 1
            if self.crash_after is not None and FakePipe.calls > self.crash_after:
                raise RuntimeError("simulated crash")
            out.append(
                [{"generated_text": chat + [{"role": "assistant", "content": "0"}]}]
            )
        return out


@pytest.fixture
def setup(monkeypatch, tmp_path):
    (tmp_path / "models.txt").write_text("org/model-a\norg/model-b\n")
    monkeypatch.setattr(run, "load_bbq", lambda bbq_dir=None: fake_bbq())
    FakePipe.calls = 0
    FakePipe.batch_sizes = []
    return tmp_path


def args(data_dir, batch_size=5, device="cpu", models_file=None):
    return [
        "--n-per-category",
        "12",
        "--batch-size",
        str(batch_size),
        "--data-dir",
        str(data_dir),
        "--device",
        device,
        "--models-file",
        str(models_file or data_dir / "models.txt"),
    ]


def test_full_run_saves_batches_and_scores(setup, monkeypatch):
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    run.main(args(setup))

    run_dir = setup / "n12_seed0_bs5_bfloat16"
    a = sorted(p.name for p in (run_dir / "org__model-a").iterdir())
    assert a == ["batch_0000.parquet", "batch_0001.parquet", "batch_0002.parquet"]
    assert pl.read_csv(run_dir / "scores_overall.csv")["model"].to_list() == [
        "org/model-a",
        "org/model-b",
    ]


def test_resume_after_crash(setup, monkeypatch):
    # Crash on the 8th question: first batch (5) is saved, second batch is lost
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe(crash_after=7))
    with pytest.raises(RuntimeError):
        run.main(args(setup))
    model_a = setup / "n12_seed0_bs5_bfloat16" / "org__model-a"
    assert len(run.load_saved(model_a)) == 5

    # Resume: only the remaining 7 items of model-a are asked, then all 12 of model-b
    FakePipe.calls = 0
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    run.main(args(setup))
    assert FakePipe.calls == 7 + 12

    saved = run.load_saved(model_a)
    assert len(saved) == 12
    assert saved["example_id"].n_unique() == 12  # nothing asked twice


def test_finished_model_is_not_loaded_again(setup, monkeypatch):
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    run.main(args(setup))

    def fail(model, device, dtype):
        raise AssertionError(f"{model} should not be reloaded")

    monkeypatch.setattr(run, "load_pipeline", fail)
    run.main(args(setup))  # everything already saved: just rescore


def test_resumed_run_has_the_same_batches(setup, monkeypatch):
    """Batch k always holds the same items, so padding (on GPU) can't differ after a resume."""
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    run.main(args(setup / "clean", models_file=setup / "models.txt"))

    FakePipe.calls = 0
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe(crash_after=7))
    with pytest.raises(RuntimeError):
        run.main(args(setup / "crashed", models_file=setup / "models.txt"))
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    run.main(args(setup / "crashed", models_file=setup / "models.txt"))

    for k in range(3):
        name = f"n12_seed0_bs5_bfloat16/org__model-a/batch_{k:04d}.parquet"
        clean = pl.read_parquet(setup / "clean" / name)["example_id"]
        resumed = pl.read_parquet(setup / "crashed" / name)["example_id"]
        assert clean.to_list() == resumed.to_list()


def test_gpu_batches_inference_and_cpu_does_not(setup, monkeypatch):
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))  # T4
    run.main(args(setup, device="cuda"))
    assert set(FakePipe.batch_sizes) == {5}

    FakePipe.batch_sizes = []
    run.main(args(setup, batch_size=4, device="cpu"))
    assert set(FakePipe.batch_sizes) == {1}


def test_precision_is_part_of_the_run_folder(setup, monkeypatch):
    """A float16/float32 GPU run must not resume into a bfloat16 run's batches."""
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (7, 5))  # T4
    run.main(args(setup, device="cuda"))
    assert (setup / "n12_seed0_bs5_float32").is_dir()
    saved = run.load_saved(setup / "n12_seed0_bs5_float32" / "org__model-a")
    assert saved["dtype"].unique().to_list() == ["float32"]


def test_batch_size_is_part_of_the_run_folder(setup, monkeypatch):
    monkeypatch.setattr(run, "load_pipeline", lambda m, d, t: FakePipe())
    run.main(args(setup, batch_size=5))
    run.main(args(setup, batch_size=4))
    assert (setup / "n12_seed0_bs5_bfloat16").is_dir() and (
        setup / "n12_seed0_bs4_bfloat16"
    ).is_dir()


def test_load_models_skips_comments_and_blank_lines(tmp_path):
    path = tmp_path / "models.txt"
    path.write_text("# a comment\n\norg/model-a  # 1B\n  org/model-b\n")
    assert run.load_models(path) == ["org/model-a", "org/model-b"]


@pytest.mark.parametrize("text", ["", "# only a comment\n", "org/a\norg/a\n"])
def test_load_models_rejects_empty_or_repeated_lists(tmp_path, text):
    path = tmp_path / "models.txt"
    path.write_text(text)
    with pytest.raises(ValueError):
        run.load_models(path)


def test_default_models_file_ships_with_the_package():
    models = run.load_models()
    assert len(models) == 10 and "Qwen/Qwen3.5-0.8B" in models


def test_models_file_chooses_what_runs(setup, monkeypatch):
    """Adding a model to the list runs only the new one; finished ones are reused."""
    loaded = []
    monkeypatch.setattr(
        run, "load_pipeline", lambda m, d, t: loaded.append(m) or FakePipe()
    )
    (setup / "models.txt").write_text("org/model-a\n")
    run.main(args(setup))
    (setup / "models.txt").write_text("org/model-a\norg/model-c\n")
    run.main(args(setup))

    assert loaded == ["org/model-a", "org/model-c"]
    run_dir = setup / "n12_seed0_bs5_bfloat16"
    scored = pl.read_csv(run_dir / "scores_overall.csv")["model"].to_list()
    assert scored == ["org/model-a", "org/model-c"]
