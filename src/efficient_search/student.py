"""MiniLM cross-encoder student: raw scalar classification logit."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def load_tokenizer(cfg: dict[str, Any]):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(
        cfg["model"], revision=cfg["revision"], local_files_only=True
    )


def token_count(tok, query: str, doc: str) -> int:
    return len(tok(query, doc, truncation=False, add_special_tokens=True)["input_ids"])


def load_model(cfg: dict[str, Any], device: str):
    import torch
    from transformers import AutoModelForSequenceClassification

    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"], revision=cfg["revision"], dtype=torch.float32, local_files_only=True
    )
    if model.config.num_labels != 1:
        raise RuntimeError("student must have a single regression logit")
    return model.to(device)


def encode(tok, cfg: dict[str, Any], pairs: Sequence[tuple[str, str]], device: str):
    enc = tok(
        [q for q, _ in pairs],
        [d for _, d in pairs],
        padding=True,
        truncation=False,
        return_tensors="pt",
    )
    if enc["input_ids"].shape[1] > cfg["max_length"]:
        raise ValueError("student input exceeds the token ceiling")
    return {k: v.to(device) for k, v in enc.items()}


def score_pairs(
    model, tok, cfg: dict[str, Any], pairs: Sequence[tuple[str, str]], device: str,
    batch_size: int = 20,
) -> list[float]:
    import torch

    model.eval()
    out: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(pairs), batch_size):
            enc = encode(tok, cfg, pairs[start : start + batch_size], device)
            out.extend(model(**enc).logits[:, 0].float().cpu().tolist())
    return out
