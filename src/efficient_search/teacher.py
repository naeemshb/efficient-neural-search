"""Qwen3-Reranker teacher: model-card prompt, raw ``yes`` minus ``no`` logit, resumable cache."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from efficient_search.ioutil import ARTIFACTS, atomic_write_json, sha256_json

PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query "
    'and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_body(instruction: str, query: str, doc: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


class TeacherTokenizer:
    """Prompt construction and token accounting; needs no model weights."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        from transformers import AutoTokenizer

        self.cfg = cfg
        self.tok = AutoTokenizer.from_pretrained(
            cfg["model"], revision=cfg["revision"], padding_side="left", local_files_only=True
        )
        self.prefix_ids = self.tok.encode(PREFIX, add_special_tokens=False)
        self.suffix_ids = self.tok.encode(SUFFIX, add_special_tokens=False)
        self.yes_id = self.tok.convert_tokens_to_ids("yes")
        self.no_id = self.tok.convert_tokens_to_ids("no")
        for word, tid in (("yes", self.yes_id), ("no", self.no_id)):
            if self.tok.encode(word, add_special_tokens=False) != [tid] or self.tok.decode([tid]) != word:
                raise RuntimeError(f"token id check failed for {word!r}: {tid}")
        self.pad_id = self.tok.pad_token_id
        if self.pad_id is None:
            raise RuntimeError("teacher tokenizer has no pad token")

    def encode(self, query: str, doc: str) -> list[int]:
        body = self.tok.encode(
            format_body(self.cfg["instruction"], query, doc), add_special_tokens=False
        )
        return self.prefix_ids + body + self.suffix_ids


class Teacher(TeacherTokenizer):
    def __init__(self, cfg: dict[str, Any], device: str, dtype: str = "float32") -> None:
        import torch
        from transformers import AutoModelForCausalLM

        super().__init__(cfg)
        self.torch = torch
        self.device = device
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                cfg["model"],
                revision=cfg["revision"],
                dtype=getattr(torch, dtype),
                local_files_only=True,
            )
            .to(device)
            .eval()
        )

    def score_ids(self, batch: Sequence[list[int]], keep_last_only: bool = True) -> list[float]:
        """Raw final-position logit for ``yes`` minus ``no``; inputs are left-padded."""
        torch = self.torch
        width = max(len(ids) for ids in batch)
        if width > self.cfg["max_length"]:
            raise ValueError(f"input of {width} tokens exceeds the ceiling")
        input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for row, ids in enumerate(batch):
            input_ids[row, width - len(ids) :] = torch.tensor(ids)
            mask[row, width - len(ids) :] = 1
        kwargs = {"logits_to_keep": 1} if keep_last_only else {}
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids.to(self.device),
                attention_mask=mask.to(self.device),
                use_cache=False,
                **kwargs,
            ).logits[:, -1, :]
            diff = logits[:, self.yes_id].float() - logits[:, self.no_id].float()
            return diff.cpu().tolist()


# --------------------------------------------------------------------------- cache


def protocol_fingerprint(cfg: dict[str, Any], student_cfg: dict[str, Any], runtime: dict) -> str:
    """Everything that can change a teacher score, apart from the pair itself."""
    return sha256_json(
        {
            "model": cfg["model"],
            "revision": cfg["revision"],
            "instruction": cfg["instruction"],
            "prefix": PREFIX,
            "suffix": SUFFIX,
            "max_length": cfg["max_length"],
            "padding_side": "left",
            "score": "logit(yes) - logit(no) at final position",
            # the shared text boundary depends on the student tokenizer too
            "span_student_model": student_cfg["model"],
            "span_student_revision": student_cfg["revision"],
            "span_student_max_length": student_cfg["max_length"],
            **runtime,
        }
    )


class ScoreCache:
    """Append-only JSONL keyed by (query id, doc id, text hash) under one protocol fingerprint.

    Loading rejects a cache written under another protocol, non-finite scores and
    conflicting duplicates, and discards an incomplete trailing line left by an
    interrupted write (readers ignore it; the next writer removes it).
    """

    def __init__(self, name: str, fingerprint: str, meta: dict[str, Any]) -> None:
        self.dir = ARTIFACTS / "teacher_scores" / name / fingerprint[:16]
        self.path = self.dir / "scores.jsonl"
        self.fingerprint = fingerprint
        self.scores: dict[tuple[str, str, str], float] = {}
        self.dir.mkdir(parents=True, exist_ok=True)
        meta_path = self.dir / "protocol.json"
        if meta_path.exists():
            stored = json.loads(meta_path.read_text())
            if stored.get("fingerprint") != fingerprint:
                raise RuntimeError(f"stale cache at {self.dir}: protocol fingerprint differs")
        else:
            atomic_write_json(meta_path, {"fingerprint": fingerprint, **meta})
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        raw = self.path.read_bytes()
        complete = raw[: raw.rfind(b"\n") + 1]
        self._complete_bytes = len(complete)  # a partial last line is ignored here
        self._has_partial_tail = len(complete) != len(raw)
        for line in complete.decode("utf-8").splitlines():
            row = json.loads(line)
            key = (row["query_id"], row["doc_id"], row["text_sha"])
            score = row["score"]
            if not isinstance(score, float) or not math.isfinite(score):
                raise RuntimeError(f"invalid cached score for {key}")
            if key in self.scores and self.scores[key] != score:
                raise RuntimeError(f"conflicting duplicate cache rows for {key}")
            self.scores[key] = score

    def get(self, query_id: str, doc_id: str, text_sha: str) -> float | None:
        return self.scores.get((query_id, doc_id, text_sha))

    def add_many(self, rows: Iterable[tuple[str, str, str, float]]) -> None:
        lines = []
        for query_id, doc_id, sha, score in rows:
            if not math.isfinite(score):
                raise RuntimeError(f"non-finite teacher score for {query_id},{doc_id}")
            self.scores[(query_id, doc_id, sha)] = float(score)
            lines.append(
                json.dumps(
                    {"query_id": query_id, "doc_id": doc_id, "text_sha": sha, "score": float(score)}
                )
            )
        if getattr(self, "_has_partial_tail", False):  # only a writer repairs the file
            with open(self.path, "r+b") as fh:
                fh.truncate(self._complete_bytes)
            self._has_partial_tail = False
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write("".join(line + "\n" for line in lines))
            fh.flush()
            os.fsync(fh.fileno())


def cache_path_exists(path: Path) -> bool:
    return path.exists()
