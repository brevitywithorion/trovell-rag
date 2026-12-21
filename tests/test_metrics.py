"""Unit tests for pure-Python retrieval metrics in tests/metrics.py."""

from __future__ import annotations

import math

import pytest

from tests.metrics import (
    dcg_at_k,
    evidence_in_context,
    mrr,
    ndcg_at_k,
    recall_at_k,
)


class TestRecallAtK:
    def test_hand_computed_partial_recall(self):
        # 2 of 4 relevant items appear in top-3 -> 2/4 = 0.5
        assert recall_at_k(["a", "x", "b", "c"], ["a", "b", "c", "d"], k=3) == pytest.approx(0.5)

    def test_perfect_ranking_scores_one(self):
        assert recall_at_k([1, 2, 3], [1, 2, 3], k=3) == 1.0

    def test_empty_retrieved_or_relevant_scores_zero(self):
        assert recall_at_k([], ["a", "b"], k=5) == 0.0
        assert recall_at_k(["a", "b"], [], k=5) == 0.0

    def test_deduplicates_retrieved_hits(self):
        # Duplicate 'a' must only count once, so recall is 1/2 = 0.5 (not 1.0)
        assert recall_at_k(["a", "a", "x"], ["a", "b"], k=3) == pytest.approx(0.5)


class TestMRR:
    def test_hand_computed_ranks(self):
        assert mrr(["x", "y", "a", "b"], ["a", "b"]) == pytest.approx(1.0 / 3.0)
        assert mrr(["x", "a"], ["a"]) == pytest.approx(0.5)

    def test_perfect_ranking_scores_one(self):
        assert mrr(["a", "b"], ["a"]) == 1.0

    def test_empty_or_no_hit_scores_zero(self):
        assert mrr([], ["a"]) == 0.0
        assert mrr(["x", "y"], ["a"]) == 0.0


class TestDCGAtK:
    def test_hand_computed_dcg(self):
        # rank 1: 3 / log2(2) = 3.0
        # rank 2: 0 / log2(3) = 0.0
        # rank 3: 2 / log2(4) = 2 / 2 = 1.0
        # rank 4 excluded by k=3
        grades = {"a": 3.0, "b": 2.0, "c": 1.0}
        expected = 3.0 / math.log2(2) + 0.0 / math.log2(3) + 2.0 / math.log2(4)
        assert dcg_at_k(["a", "x", "b", "c"], grades, k=3) == pytest.approx(expected)
        assert expected == pytest.approx(4.0)

    def test_empty_ranking_scores_zero(self):
        assert dcg_at_k([], {"a": 3.0}, k=5) == 0.0


class TestNDCGAtK:
    def test_hand_computed_ndcg(self):
        # Ideal order for k=3: a (3), b (2), c (1)
        # ideal = 3/log2(2) + 2/log2(3) + 1/log2(4) = 3 + 2/log2(3) + 0.5
        # actual for ["b", "x", "a"]: 2/log2(2) + 0 + 3/log2(4) = 2 + 1.5 = 3.5
        grades = {"a": 3.0, "b": 2.0, "c": 1.0}
        ideal = 3.0 / math.log2(2) + 2.0 / math.log2(3) + 1.0 / math.log2(4)
        actual = 2.0 / math.log2(2) + 3.0 / math.log2(4)
        assert ndcg_at_k(["b", "x", "a"], grades, k=3) == pytest.approx(actual / ideal)

    def test_perfect_ranking_scores_one(self):
        grades = {"a": 3.0, "b": 2.0, "c": 1.0}
        assert ndcg_at_k(["a", "b", "c"], grades, k=3) == pytest.approx(1.0)

    def test_unsorted_grades_with_top_k_truncation(self):
        # Four grades in unsorted dict order: 1, 3, 0, 2.
        # Ideal top-2 by grade is 3 then 2 (sorting), and the grades
        # 1 and 0 are dropped (top-K truncation).
        # ideal = 3/log2(2) + 2/log2(3)
        # retrieved ["b", "c", ...] with k=2: grades 2, 1
        # actual = 2/log2(2) + 1/log2(3)
        grades = {"c": 1.0, "a": 3.0, "d": 0.0, "b": 2.0}
        ideal = 3.0 / math.log2(2) + 2.0 / math.log2(3)
        actual = 2.0 / math.log2(2) + 1.0 / math.log2(3)
        assert ndcg_at_k(["b", "c", "a", "d"], grades, k=2) == pytest.approx(actual / ideal)

    def test_empty_ranking_or_zero_ideal_scores_zero(self):
        assert ndcg_at_k([], {"a": 3.0}, k=5) == 0.0
        assert ndcg_at_k(["a"], {}, k=5) == 0.0
        assert ndcg_at_k(["a"], {"a": 0.0}, k=5) == 0.0


class TestEvidenceInContext:
    def test_matches_child_or_parent_case_insensitively(self):
        hits = [{"text": "child chunk", "parent_text": "Box 1 reports WAGES"}]
        assert evidence_in_context(hits, "wages", k=1) == 1.0
        assert evidence_in_context(hits, "WAGES", k=1) == 1.0
        assert evidence_in_context(hits, "missing", k=1) == 0.0

    def test_respects_k_cutoff(self):
        hits = [
            {"text": "no match", "parent_text": ""},
            {"text": "target phrase", "parent_text": ""},
        ]
        assert evidence_in_context(hits, "target phrase", k=1) == 0.0
        assert evidence_in_context(hits, "target phrase", k=2) == 1.0

    def test_empty_hits_and_empty_phrase(self):
        assert evidence_in_context([], "wages", k=5) == 0.0
        assert evidence_in_context([{"text": "wages"}], "", k=5) is None
