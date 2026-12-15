"""Regression tests for CJK character tokenization in the BM25 index."""

import re

import pytest

from trovell.bm25 import BM25Index, contains_cjk, tokenize


def test_japanese_kanji_and_kana_are_individual_tokens():
    assert tokenize("日本語のテキストトークナイザ") == list("日本語のテキストトークナイザ")


def test_cjk_detection_retains_its_existing_query_side_behavior():
    assert contains_cjk("\u30fb") is True
    assert contains_cjk("\ua000") is True
    assert tokenize("\u30fb") == []
    assert tokenize("\ua000\ua001") == ["\ua000\ua001"]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("中文分词测试", list("中文分词测试")),
        ("한국어", list("한국어")),
        ("\u3400\uf900", ["\u3400", "\uf900"]),
        ("foo日本語bar", ["foo", "日", "本", "語", "bar"]),
        ("GPT4日本語v2_test", ["gpt4", "日", "本", "語", "v2_test"]),
        ("カタカナ・日本語、foo", list("カタカナ日本語") + ["foo"]),
    ],
)
def test_cjk_and_mixed_script_boundaries(text, expected):
    assert tokenize(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Latin words",
        "GPT4 123456",
        "v2_test foo_bar",
        "naïve café résumé",
        "Ελληνικά κείμενο",
        "Русский текст",
        "اللغة العربية",
    ],
)
def test_non_cjk_word_runs_match_the_original_tokenizer(text):
    assert tokenize(text) == re.findall(r"\w+", text.lower(), flags=re.UNICODE)


def test_japanese_search_matches_a_substring_and_ranks_the_target_first():
    index = BM25Index()
    index.add_doc("target", "日本語のテキストトークナイザ", meta={"language": "ja"})
    index.add_doc("related", "日本史の資料")
    index.add_doc("unrelated", "中文分词教程")

    assert index.search("日本語")[0][0] == "target"
    assert [doc_id for doc_id, _ in index.search("語")] == ["target"]
    doc_id, score, meta = index.search_with_meta("日本語")[0]
    assert (doc_id, meta) == ("target", {"language": "ja"})
    assert score > 0
    assert index.search("火山") == []
    assert index.search_with_meta("火山") == []


def test_chinese_search_matches_han_characters_with_distractors():
    index = BM25Index()
    index.add_doc("target", "中文分词测试", meta={"language": "zh"})
    index.add_doc("related", "中药研究报告")
    index.add_doc("unrelated", "日本史資料")

    assert index.search("中文")[0][0] == "target"
    assert [doc_id for doc_id, _ in index.search("文")] == ["target"]
    assert index.search_with_meta("分词")[0][2] == {"language": "zh"}
    assert index.search("火山") == []
