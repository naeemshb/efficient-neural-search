"""SciFact (BEIR) loading, integrity checks and the grouped development split.

Access to the official test judgments is gated: only the data-integrity check
and the final frozen evaluator may load them.  The ``metadata`` field of
``queries.jsonl`` carries evidence annotations for every split and is never read.
"""

from __future__ import annotations

import csv
import json
import random
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from efficient_search.ioutil import DATA, sha256_file, sha256_json

SCIFACT_DIR = DATA / "scifact"
ARCHIVE = DATA / "raw" / "scifact.zip"
_TEST_PURPOSES = {"integrity", "final_eval"}


class DataIntegrityError(RuntimeError):
    pass


@dataclass(frozen=True)
class Dataset:
    docs: dict[str, str]  # doc id -> "title\nabstract"
    queries: dict[str, str]  # every query id -> claim text
    train_qrels: dict[str, set[str]]  # query id -> positive doc ids
    test_query_ids: list[str]
    empty_fields: dict[str, list[str]]


def verify_archive(expected_sha256: str, archive: Path = ARCHIVE) -> str:
    if not archive.exists():
        raise DataIntegrityError(f"missing archive {archive}; run `prepare --download`")
    actual = sha256_file(archive)
    if expected_sha256 and actual != expected_sha256:
        raise DataIntegrityError(f"archive sha256 {actual} != pinned {expected_sha256}")
    return actual


def extract_archive(archive: Path = ARCHIVE) -> None:
    with zipfile.ZipFile(archive) as zf:
        for name in zf.namelist():
            if name.startswith("/") or ".." in Path(name).parts:
                raise DataIntegrityError(f"unsafe path in archive: {name}")
        zf.extractall(DATA)


def build_doc_text(title: str, abstract: str) -> str:
    return f"{title}\n{abstract}"


def _read_qrels(path: Path) -> tuple[dict[str, set[str]], int]:
    qrels: dict[str, set[str]] = {}
    rows = 0
    seen: set[tuple[str, str]] = set()
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh, delimiter="\t")
        header = next(reader)
        if header != ["query-id", "corpus-id", "score"]:
            raise DataIntegrityError(f"unexpected qrels header in {path}: {header}")
        for qid, did, score in reader:
            qid, did = str(qid).strip(), str(did).strip()
            if (qid, did) in seen:
                raise DataIntegrityError(f"duplicate judgment {qid},{did} in {path}")
            seen.add((qid, did))
            rows += 1
            if int(score) <= 0:
                raise DataIntegrityError(f"non-positive judgment {qid},{did} in {path}")
            qrels.setdefault(qid, set()).add(did)
    return qrels, rows


def load_test_qrels(purpose: str, root: Path = SCIFACT_DIR) -> dict[str, set[str]]:
    """Official test judgments.  Only integrity checks and the final evaluator may call this."""
    if purpose not in _TEST_PURPOSES:
        raise PermissionError("test judgments are sealed; purpose must be integrity or final_eval")
    return _read_qrels(root / "qrels" / "test.tsv")[0]


def load_dataset(root: Path = SCIFACT_DIR) -> Dataset:
    docs: dict[str, str] = {}
    empty: dict[str, list[str]] = {"title": [], "abstract": []}
    with open(root / "corpus.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            did = str(row["_id"]).strip()
            if did in docs:
                raise DataIntegrityError(f"duplicate document id {did}")
            title, abstract = row.get("title") or "", row.get("text") or ""
            if not title.strip():
                empty["title"].append(did)
            if not abstract.strip():
                empty["abstract"].append(did)
            docs[did] = build_doc_text(title, abstract)

    queries: dict[str, str] = {}
    with open(root / "queries.jsonl", encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)  # row["metadata"] is deliberately ignored
            qid = str(row["_id"]).strip()
            if qid in queries:
                raise DataIntegrityError(f"duplicate query id {qid}")
            if not (row.get("text") or "").strip():
                raise DataIntegrityError(f"empty query text for {qid}")
            queries[qid] = row["text"]

    train_qrels, _ = _read_qrels(root / "qrels" / "train.tsv")
    # Only the query ids of the test split are exposed here, never its judgments.
    test_ids = sorted(_read_qrels(root / "qrels" / "test.tsv")[0], key=_id_key)
    return Dataset(docs, queries, train_qrels, test_ids, empty)


def _id_key(value: str) -> tuple[int, str]:
    """Stable ordering for ids: numeric ids in numeric order, anything else after."""
    return (int(value), "") if value.isdigit() else (1 << 62, value)


def check_inventory(ds: Dataset, expected: dict[str, Any], root: Path = SCIFACT_DIR) -> dict:
    test_qrels, test_rows = _read_qrels(root / "qrels" / "test.tsv")
    _, train_rows = _read_qrels(root / "qrels" / "train.tsv")
    counts = {
        "documents": len(ds.docs),
        "train_queries": len(ds.train_qrels),
        "train_qrels": train_rows,
        "test_queries": len(test_qrels),
        "test_qrels": test_rows,
    }
    for key, value in counts.items():
        if value != expected[f"expected_{key}"]:
            raise DataIntegrityError(f"{key}: found {value}, expected {expected[f'expected_{key}']}")
    overlap = set(ds.train_qrels) & set(test_qrels)
    if overlap:
        raise DataIntegrityError(f"{len(overlap)} query ids appear in both train and test")
    for name, qrels in (("train", ds.train_qrels), ("test", test_qrels)):
        for qid, dids in qrels.items():
            if qid not in ds.queries:
                raise DataIntegrityError(f"{name} query {qid} has no text")
            missing = dids - ds.docs.keys()
            if missing:
                raise DataIntegrityError(f"{name} query {qid} judges unknown docs {sorted(missing)}")
    counts["queries_file_rows"] = len(ds.queries)
    counts["queries_without_judgments"] = len(ds.queries) - len(ds.train_qrels) - len(test_qrels)
    counts["empty_titles"] = len(ds.empty_fields["title"])
    counts["empty_abstracts"] = len(ds.empty_fields["abstract"])
    return counts


def normalize_claim(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {i: i for i in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb), key=_id_key)
            self.parent[hi] = lo


def group_queries(queries: dict[str, str], qrels: dict[str, set[str]]) -> list[list[str]]:
    """Connected components over 'same normalized claim' and 'shares a positive document'."""
    ids = sorted(qrels, key=_id_key)
    uf = _UnionFind(ids)
    first_by_key: dict[tuple[str, str], str] = {}
    for qid in ids:
        keys = [("claim", normalize_claim(queries[qid]))]
        keys += [("doc", d) for d in sorted(qrels[qid])]
        for key in keys:
            if key in first_by_key:
                uf.union(qid, first_by_key[key])
            else:
                first_by_key[key] = qid
    groups: dict[str, list[str]] = {}
    for qid in ids:
        groups.setdefault(uf.find(qid), []).append(qid)
    return sorted(groups.values(), key=lambda g: _id_key(g[0]))


def make_split(ds: Dataset, seed: int, dev_fraction: float) -> dict[str, Any]:
    """Deterministic grouped fit/dev split of the training queries."""
    test_claims = {normalize_claim(ds.queries[q]) for q in ds.test_query_ids}
    excluded = sorted(
        (q for q in ds.train_qrels if normalize_claim(ds.queries[q]) in test_claims), key=_id_key
    )
    kept = {q: d for q, d in ds.train_qrels.items() if q not in set(excluded)}
    groups = group_queries(ds.queries, kept)
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    target = round(dev_fraction * len(kept))
    dev: list[str] = []
    for index in order:
        if len(dev) + len(groups[index]) <= target:
            dev.extend(groups[index])
        if len(dev) == target:
            break
    dev_set = set(dev)
    fit = sorted((q for q in kept if q not in dev_set), key=_id_key)
    dev = sorted(dev, key=_id_key)
    manifest = {
        "seed": seed,
        "dev_fraction_requested": dev_fraction,
        "train_queries": len(ds.train_qrels),
        "excluded_test_claim_duplicates": excluded,
        "groups": len(groups),
        "groups_with_more_than_one_query": sum(len(g) > 1 for g in groups),
        "largest_group": max(len(g) for g in groups),
        "fit_queries": len(fit),
        "dev_queries": len(dev),
        "fit_ids": fit,
        "dev_ids": dev,
    }
    manifest["fingerprint"] = sha256_json({"fit": fit, "dev": dev})
    return manifest


def pilot_dev_queries(dev_ids: list[str], n: int, seed: int) -> list[str]:
    """First ``n`` development queries from a seeded shuffle of the sorted ids."""
    ids = sorted(dev_ids, key=_id_key)
    random.Random(seed).shuffle(ids)
    return ids[:n]
