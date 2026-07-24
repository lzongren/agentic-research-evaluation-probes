"""Tests for citation extraction helpers."""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from probes._extract import extract_uncited_sentences


def test_extract_uncited_sentences_returns_only_uncited():
    content = (
        "Transformers dominate NLP benchmarks [^1]. "
        "They were introduced in 2017. "
        "Accuracy reached 95% [^2]. "
        "This marks a clear shift."
    )
    uncited = extract_uncited_sentences(content)
    assert uncited == [
        "They were introduced in 2017.",
        "This marks a clear shift.",
    ]


def test_extract_uncited_sentences_empty_when_all_cited():
    content = "First claim [^1]. Second claim [^2]."
    assert extract_uncited_sentences(content) == []
