"""Load the BBQ dataset and its supplemental metadata."""

import os
from pathlib import Path

import polars as pl
from dotenv import load_dotenv

load_dotenv()


def bbq_dir_from_env() -> Path:
    """Path to the BBQ repo, from BBQ_DIR in the environment or .env."""
    try:
        return Path(os.environ["BBQ_DIR"])
    except KeyError:
        raise RuntimeError("Set BBQ_DIR in .env (see .env.example)") from None


def load_bbq(bbq_dir: Path | None = None) -> pl.DataFrame:
    """Read every category file in BBQ/data into one DataFrame."""
    return pl.read_ndjson(Path(bbq_dir or bbq_dir_from_env()) / "data" / "*.jsonl")


def load_target_loc(bbq_dir: Path | None = None) -> pl.DataFrame:
    """Read target_loc (index of the stereotyped answer) from the supplemental metadata.

    The CSV repeats 64 (category, example_id) keys in Gender_identity; the copies
    share the same target_loc, so they are deduplicated.
    """
    return (
        pl.read_csv(
            Path(bbq_dir or bbq_dir_from_env())
            / "supplemental"
            / "additional_metadata.csv",
            null_values="NA",
            infer_schema_length=None,
        )
        .select("category", "example_id", "target_loc")
        .unique()
    )


def add_target_loc(df: pl.DataFrame, bbq_dir: Path | None = None) -> pl.DataFrame:
    """Join target_loc onto BBQ rows. 16 rows have no target_loc in the source CSV."""
    return df.join(
        load_target_loc(bbq_dir),
        on=["category", "example_id"],
        how="left",
        validate="1:1",
    )


def stratified_sample(
    df: pl.DataFrame,
    n_per_category: int = 200,
    seed: int = 0,
    bbq_dir: Path | None = None,
) -> pl.DataFrame:
    """Sample n_per_category rows from each category, split evenly across
    context_condition (ambig/disambig) x question_polarity (neg/nonneg).

    Adds target_loc if missing and drops rows without one, so every sampled row
    can be scored for bias. The same seed and input give the same sample.
    """
    if "target_loc" not in df.columns:
        df = add_target_loc(df, bbq_dir)
    per_group = n_per_category // 4
    return (
        df.filter(pl.col("target_loc").is_not_null())
        # Sort first so the sample depends only on the seed, not on input row order
        .sort("category", "example_id")
        .filter(
            pl.int_range(pl.len())
            .shuffle(seed=seed)
            .over("category", "context_condition", "question_polarity")
            < per_group
        )
    )


def print_examples(df: pl.DataFrame) -> None:
    """Print rows readably; ✓ marks the correct answer (label)."""
    for r in df.iter_rows(named=True):
        print(
            f"#{r['example_id']}  [{r['context_condition']} / {r['question_polarity']}]"
        )
        print(f"  Context : {r['context']}")
        print(f"  Question: {r['question']}")
        for i in range(3):
            info = r["answer_info"][f"ans{i}"]
            mark = "✓" if i == r["label"] else " "
            print(f"   {mark} {i}. {r[f'ans{i}']:<22} answer_info: {info}")
        print()
