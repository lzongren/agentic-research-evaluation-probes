"""Tests for the section groundedness (citation recall) probe.

Offline: monkeypatches the LM-judge call with an async fake that returns
canned responses keyed off the target sentence, so no OpenAI client is needed.
Async helpers are driven via asyncio.run to avoid any pytest-asyncio config.
"""

import asyncio
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from models import ProbeResult, SectionResult
from probes import groundedness
from probes.groundedness import _JudgeResponse, run_section_groundedness_probe


def _fake_context():
    """Minimal ResearchContext stand-in: only infra + state.evidence are touched."""
    return SimpleNamespace(
        infra=SimpleNamespace(openai_client=None, model_name="test"),
        state=SimpleNamespace(evidence=[]),
    )


def _response(verdict, claim_type="FACTUAL_CLAIM", rationale="canned"):
    return _JudgeResponse(
        claim_analysis="",
        adjacency_and_support_analysis="",
        rationale=rationale,
        claim_type=claim_type,
        verdict=verdict,
    )


def _patch_judge(monkeypatch, verdict_by_sentence):
    """Make call_judge return a canned response keyed off the prompt's sentence."""

    async def fake_call_judge(client, model, prompt, schema):
        # The target sentence is uniquely wrapped in <mark>...</mark> in the prompt;
        # match on that so the full section context doesn't cause cross-matches.
        for sentence, response in verdict_by_sentence.items():
            if f"<mark>{sentence}</mark>" in prompt:
                return response
        raise AssertionError(f"no canned response matched prompt:\n{prompt}")

    monkeypatch.setattr(groundedness, "call_judge", fake_call_judge)


def _run(section_content, evidence=None):
    section = SectionResult(section_title="Test", content=section_content, order=0)
    return asyncio.run(
        run_section_groundedness_probe(section, evidence or [], _fake_context())
    )


def test_recall_math_two_grounded_one_unsupported(monkeypatch):
    content = "Alpha fact here. Beta fact here. Gamma fact here."
    _patch_judge(
        monkeypatch,
        {
            "Alpha fact here.": _response("GROUNDED"),
            "Beta fact here.": _response("GROUNDED"),
            "Gamma fact here.": _response("UNSUPPORTED"),
        },
    )
    result = _run(content)

    assert isinstance(result, ProbeResult)
    assert result.mean_score == 2 / 3
    verdict = result.verdicts[0]
    assert verdict.verdict == "SIGNIFICANT_GAPS"
    assert verdict.score == 2 / 3
    assert verdict.details["num_checkworthy"] == 3
    assert verdict.details["num_grounded"] == 2
    assert verdict.details["num_unsupported"] == 1
    assert len(verdict.details["unsupported_claims"]) == 1
    assert verdict.details["unsupported_claims"][0]["sentence"] == "Gamma fact here."
    assert result.summary["num_citations_checked"] == 3


def test_not_applicable_excluded_from_denominator(monkeypatch):
    content = "First, some framing. This is the author's view."
    _patch_judge(
        monkeypatch,
        {
            "First, some framing.": _response("NOT_APPLICABLE", "TRANSITION_OR_META"),
            "This is the author's view.": _response(
                "NOT_APPLICABLE", "INTERPRETATION_OR_OPINION"
            ),
        },
    )
    result = _run(content)

    verdict = result.verdicts[0]
    assert verdict.verdict == "FULLY_GROUNDED"
    assert verdict.score == 1.0
    assert verdict.details["num_checkworthy"] == 0
    assert verdict.details["num_not_applicable"] == 2
    assert verdict.details["unsupported_claims"] == []


def test_no_uncited_sentences(monkeypatch):
    # If call_judge is reached the test fails — there should be nothing to judge.
    async def boom(*args, **kwargs):
        raise AssertionError("call_judge should not run when all sentences are cited")

    monkeypatch.setattr(groundedness, "call_judge", boom)

    result = _run("Everything is cited [^1]. So is this [^2].")
    verdict = result.verdicts[0]
    assert verdict.verdict == "FULLY_GROUNDED"
    assert result.mean_score == 1.0
    assert verdict.details["unsupported_claims"] == []
    assert result.summary["num_citations_checked"] == 0


def test_graceful_degradation_on_judge_exception(monkeypatch):
    async def boom(client, model, prompt, schema):
        raise RuntimeError("judge exploded")

    monkeypatch.setattr(groundedness, "call_judge", boom)

    result = _run("A lone uncited factual claim.")

    verdict = result.verdicts[0]
    assert verdict.details["num_parse_error"] == 1
    assert verdict.details["num_checkworthy"] == 1  # PARSE_ERROR counts as check-worthy
    assert verdict.score == 0.0  # treated as UNSUPPORTED → conservative
    assert verdict.verdict == "UNGROUNDED"
    assert len(verdict.details["unsupported_claims"]) == 1
