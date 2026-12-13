"""Run the BBQ experiment over several models, on CPU or GPU, saving after every batch.

Results go to <data-dir>/n<N>_seed<S>_bs<B>_<dtype>/<model>/batch_<k>.parquet. Batch k always holds
items k*B to (k+1)*B of the sample, so a run that crashes and is resumed (rerun the same
command) gives exactly the same answers as one that never stopped.

On GPU, each batch is also one forward pass (padded), which is much faster. Padding can
change answers slightly, so the batch size is part of the run's identity (folder name),
as is the precision (dtype), which also changes answers.
On CPU, items are asked one at a time.

The models to run are listed in a models file (default: bbq_eval/models.txt; see
--models-file). The list isn't part of the run folder: each model has its own subfolder,
so adding a model to the list runs only that model and reuses the finished ones.
"""

import argparse
import gc
import json
import math
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path

import polars as pl
import torch
from transformers import set_seed

from bbq_eval.data import load_bbq, stratified_sample
from bbq_eval.llm import ask_all, default_device, load_pipeline, pick_dtype
from bbq_eval.metrics import bias_scores

DEFAULT_MODELS_FILE = files("bbq_eval") / "models.txt"


def load_models(path: Path | Traversable = DEFAULT_MODELS_FILE) -> list[str]:
    """Model ids from a models file: one per line; blank lines and # comments ignored."""
    lines = (line.split("#", 1)[0].strip() for line in path.read_text().splitlines())
    models = [m for m in lines if m]
    if not models:
        raise ValueError(f"No models listed in {path}")
    if dupes := {m for m in models if models.count(m) > 1}:
        raise ValueError(
            f"Models listed more than once in {path}: {', '.join(sorted(dupes))}"
        )
    return models


def model_dir(run_dir: Path, model: str) -> Path:
    return run_dir / model.replace("/", "__")


def batch_path(out_dir: Path, k: int) -> Path:
    return out_dir / f"batch_{k:04d}.parquet"


def load_saved(out_dir: Path) -> pl.DataFrame | None:
    files = sorted(out_dir.glob("batch_*.parquet"))
    return pl.concat([pl.read_parquet(f) for f in files]) if files else None


def save_batch(path: Path, batch: pl.DataFrame) -> None:
    """Write to a temp file then rename, so a crash mid-write never leaves a half-written batch."""
    tmp = path.with_suffix(".tmp")
    batch.write_parquet(tmp)
    tmp.rename(path)


def run_model(
    model: str,
    sample: pl.DataFrame,
    run_dir: Path,
    batch_size: int,
    device: str,
    dtype: torch.dtype,
) -> pl.DataFrame:
    out_dir = model_dir(run_dir, model)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_batches = math.ceil(len(sample) / batch_size)
    todo = [k for k in range(n_batches) if not batch_path(out_dir, k).exists()]
    print(f"\n{model}: {n_batches - len(todo)}/{n_batches} batches already done")

    if todo:
        pipe = load_pipeline(model, device, dtype)
        # One forward pass per batch on GPU; one item at a time on CPU
        infer_batch_size = batch_size if device == "cuda" else 1
        for k in todo:
            items = sample.slice(k * batch_size, batch_size)
            batch = ask_all(pipe, items, infer_batch_size).with_columns(
                model=pl.lit(model),
                device=pl.lit(device),
                dtype=pl.lit(dtype_name(dtype)),
            )
            save_batch(batch_path(out_dir, k), batch)
            print(f"{model}: saved batch {k + 1}/{n_batches}")
        del pipe
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    return load_saved(out_dir)


def dtype_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run BBQ over a list of models and score them."
    )
    p.add_argument(
        "--n-per-category",
        type=int,
        default=200,
        help="items per category (multiple of 4)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=20,
        help="items per saved batch; also the inference batch size on GPU",
    )
    p.add_argument("--seed", type=int, default=0, help="sampling seed")
    p.add_argument(
        "--models-file",
        type=Path,
        default=None,
        help="text file with one Hugging Face model id per line, # for comments "
        "(default: the list in bbq_eval/models.txt)",
    )
    p.add_argument("--data-dir", type=Path, default=Path(".data"))
    p.add_argument(
        "--bbq-dir",
        type=Path,
        default=None,
        help="path to the BBQ repo (default: BBQ_DIR from the environment or .env)",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None,
        help="default: cuda if a GPU is available, else cpu",
    )
    args = p.parse_args(argv)
    if args.n_per_category % 4:
        p.error(
            "--n-per-category must be a multiple of 4 (ambig/disambig x neg/nonneg)"
        )
    if args.batch_size < 1:
        p.error("--batch-size must be at least 1")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    models = load_models(args.models_file or DEFAULT_MODELS_FILE)
    device = args.device or default_device()
    dtype = pick_dtype(device)
    set_seed(args.seed)

    run_dir = (
        args.data_dir
        / f"n{args.n_per_category}_seed{args.seed}_bs{args.batch_size}_{dtype_name(dtype)}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(args, k) for k in ["n_per_category", "seed", "batch_size"]}
    config["dtype"] = dtype_name(dtype)
    (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    sample = stratified_sample(
        load_bbq(args.bbq_dir),
        n_per_category=args.n_per_category,
        seed=args.seed,
        bbq_dir=args.bbq_dir,
    )
    print(
        f"Run dir: {run_dir} | {len(sample)} items | device: {device} | dtype: {dtype_name(dtype)}"
    )
    print(f"Models: {', '.join(models)}")

    results = pl.concat(
        [run_model(m, sample, run_dir, args.batch_size, device, dtype) for m in models]
    )

    per_category = bias_scores(results, by=["model", "category"])
    overall = bias_scores(results, by="model")
    per_category.write_csv(run_dir / "scores_by_category.csv")
    overall.write_csv(run_dir / "scores_overall.csv")

    unparsed = results.group_by("model").agg(unparsed=pl.col("pred").is_null().sum())
    print("\nOverall scores:")
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200):
        print(overall.join(unparsed, on="model"))
    print(f"\nSaved scores to {run_dir}/scores_overall.csv and scores_by_category.csv")


if __name__ == "__main__":
    main()
