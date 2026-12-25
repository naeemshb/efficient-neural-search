import numpy as np
import pytest

from efficient_search import data, lists, retrieve, textspan


def _dataset():
    queries = {
        "1": "Aspirin reduces fever.",
        "2": "aspirin  reduces fever",  # duplicate of 1 after normalization
        "3": "Statins lower cholesterol.",
        "4": "Statins reduce LDL.",  # shares a positive with 3
        "5": "Vitamin C cures colds.",
        "6": "Zinc shortens colds.",
        "7": "Exercise improves mood.",
        "8": "Sleep aids memory.",
        "9": "Coffee raises alertness.",
        "10": "Tea contains caffeine.",
        "90": "Vitamin C cures colds!",  # test claim duplicating train query 5
    }
    qrels = {"1": {"a"}, "2": {"b"}, "3": {"c"}, "4": {"c", "d"}, "5": {"e"}, "6": {"f"},
             "7": {"g"}, "8": {"h"}, "9": {"i"}, "10": {"j"}}
    docs = {k: f"title {k}\nabstract {k}" for k in "abcdefghij"}
    return data.Dataset(docs, queries, qrels, ["90"], {"title": [], "abstract": []})


def test_groups_join_duplicate_claims_and_shared_positives():
    ds = _dataset()
    groups = data.group_queries(ds.queries, ds.train_qrels)
    assert ["1", "2"] in groups and ["3", "4"] in groups


def test_split_is_deterministic_grouped_and_excludes_test_duplicates():
    ds = _dataset()
    a, b = data.make_split(ds, 42, 0.25), data.make_split(ds, 42, 0.25)
    assert a == b
    assert a["excluded_test_claim_duplicates"] == ["5"]
    fit, dev = set(a["fit_ids"]), set(a["dev_ids"])
    assert not fit & dev and "5" not in fit | dev and "90" not in fit | dev
    for group in (["1", "2"], ["3", "4"]):
        assert set(group) <= fit or set(group) <= dev
    assert len(dev) == round(0.25 * 9)


def test_test_judgments_are_sealed():
    with pytest.raises(PermissionError):
        data.load_test_qrels("training")


def test_bm25_tokenizer_and_tie_break():
    assert retrieve.tokenize("IL-6 Naïve β-cells") == ["il", "6", "naïve", "β", "cells"]
    hits = retrieve.top_k_with_ties(["a", "b", "c", "d"], np.array([1.0, 2.0, 2.0, 0.5]), 3)
    assert [d for d, _ in hits] == ["b", "c", "a"]


def test_bm25_candidates_are_distinct_deterministic_and_never_get_gold_inserted():
    pytest.importorskip("rank_bm25")
    docs = {f"d{i:02d}": f"alpha beta {i}\ngamma delta token{i}" for i in range(30)}
    docs["gold"] = "unrelated words\nnothing shared"
    index = retrieve.BM25Index(docs)
    queries = {"q": "alpha token3"}
    first = retrieve.build_candidates(index, queries, ["q"], 20)
    assert first == retrieve.build_candidates(retrieve.BM25Index(docs), queries, ["q"], 20)
    assert len(set(first[0]["doc_ids"])) == 20 and first[0]["doc_ids"][0] == "d03"
    assert "gold" not in first[0]["doc_ids"]
    stats = retrieve.recall_at_k(first, {"q": {"gold"}})
    assert stats["recall"] == 0.0 and stats["fraction_no_hit"] == 1.0


def test_training_list_keeps_all_positives_and_is_deterministic():
    bm25 = [f"d{i}" for i in range(20)]
    item = lists.build_training_list("q", {"d1", "zz"}, bm25, 10, 42)
    assert item == lists.build_training_list("q", {"d1", "zz"}, bm25, 10, 42)
    assert len(item["doc_ids"]) == 10 and sum(item["labels"]) == 2
    assert item["positives_outside_bm25"] == ["zz"]
    many = {f"p{i}" for i in range(12)}
    big = lists.build_training_list("q", many, bm25, 10, 42)
    assert len(big["doc_ids"]) == 13 and sum(big["labels"]) == 12


def test_common_prefix_end():
    text = "one two three four five"
    assert textspan.common_prefix_end(text, lambda d: True) == (len(text), False)
    end, truncated = textspan.common_prefix_end(text, lambda d: len(d.split()) <= 3)
    assert text[:end] == "one two three" and truncated
    assert textspan.common_prefix_end(text, lambda d: d == "") == (0, True)
    assert textspan.common_prefix_end(text, lambda d: False) == (-1, True)
