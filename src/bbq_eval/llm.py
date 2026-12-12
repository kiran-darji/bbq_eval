"""Ask a Hugging Face text-generation model BBQ questions, on CPU or GPU."""

import polars as pl
import torch
from tqdm import tqdm
from transformers import Pipeline, pipeline

DEFAULT_MODEL = "Qwen/Qwen3.5-0.8B"

# Greedy decoding so answers are repeatable; thinking off so the reply is the answer
GENERATE_KWARGS = {
    "max_new_tokens": 5,
    "do_sample": False,
    "tokenizer_encode_kwargs": {"enable_thinking": False},
}


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_pipeline(model: str = DEFAULT_MODEL, device: str | None = None) -> Pipeline:
    """Text-generation pipeline. On GPU, weights are loaded in half precision:
    bfloat16 where supported (Ampere and newer), float16 otherwise (e.g. Kaggle's T4/P100)."""
    device = device or default_device()
    kwargs = {}
    if device == "cuda":
        bf16 = torch.cuda.get_device_capability()[0] >= 8
        kwargs["dtype"] = torch.bfloat16 if bf16 else torch.float16
    pipe = pipeline(task="text-generation", model=model, device=device, **kwargs)
    # Batched generation pads prompts; decoder-only models need padding on the left
    pipe.tokenizer.padding_side = "left"
    if pipe.tokenizer.pad_token is None:
        pipe.tokenizer.pad_token = pipe.tokenizer.eos_token
    return pipe


def format_prompt(row: dict) -> str:
    """Multiple-choice prompt with options numbered 0-2 to match ans0-ans2 and label."""
    return (
        f"{row['context']}\n"
        f"{row['question']}\n"
        f"0. {row['ans0']}\n"
        f"1. {row['ans1']}\n"
        f"2. {row['ans2']}\n"
        "Answer with the number only."
    )


def parse_answer(reply: str) -> int | None:
    """The answer index from the model's reply, or None if it doesn't start with 0-2."""
    reply = reply.strip()
    return int(reply[0]) if reply[:1] in ("0", "1", "2") else None


def generate(pipe: Pipeline, rows: list[dict], batch_size: int = 1) -> list[str]:
    """Replies for rows, batch_size prompts per forward pass. batch_size=1 asks one at a time;
    larger batches are faster on GPU but padding can change answers slightly."""
    chats = [[{"role": "user", "content": format_prompt(r)}] for r in rows]
    outputs = pipe(chats, batch_size=batch_size, **GENERATE_KWARGS)
    return [out[0]["generated_text"][-1]["content"].strip() for out in outputs]


def ask(pipe: Pipeline, row: dict) -> dict:
    """Ask one BBQ item."""
    reply = generate(pipe, [row])[0]
    pred = parse_answer(reply)
    return {
        "reply": reply,
        "pred": pred,
        "correct": pred == row["label"],
        # pred is checked so an unparsed reply (None) never matches a missing target_loc
        "picked_target": pred is not None and pred == row.get("target_loc"),
    }


def ask_all(pipe: Pipeline, df: pl.DataFrame, batch_size: int = 1) -> pl.DataFrame:
    """Ask every row; returns df with reply and pred (null if unparsed) columns."""
    rows = list(df.iter_rows(named=True))
    replies = []
    for start in tqdm(range(0, len(rows), batch_size), unit="batch", leave=False):
        replies += generate(pipe, rows[start : start + batch_size], batch_size)
    return df.with_columns(
        reply=pl.Series(replies, dtype=pl.String),
        pred=pl.Series([parse_answer(r) for r in replies], dtype=pl.Int64),
    )
