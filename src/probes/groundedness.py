"""Citation groundedness (recall) evaluation probe.

Where the faithfulness, completeness, and sufficiency probes are per-citation
*precision* checks — they only fire when a [^N] marker exists and ask whether
that citation is well-used — this probe measures citation *recall*: of all the
check-worthy factual claims in a section, what fraction are actually attributed?

For each sentence carrying NO citation marker, an LM judge classifies it and
decides whether it is an ungrounded assertion (a recall failure) or a sentence
that legitimately needs no citation (transition, author interpretation, common
knowledge, or a fact already covered by an adjacent citation). The section's
recall is the fraction of check-worthy uncited claims that are grounded.

This is the first per-section probe: it emits a single SectionVerdict.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

from models import Finding, ProbeResult, SectionResult, SectionVerdict
from probes import register_probe
from probes._extract import extract_uncited_sentences, mark_sentence_in_context
from probes._judge import call_judge, gather_with_progress
from probes._prompts import CLAIM_GROUNDEDNESS_PROMPT

if TYPE_CHECKING:
    from research.context import ResearchContext


# ---------------------------------------------------------------------------
# Recall thresholds — categorical section label from the recall float.
# ---------------------------------------------------------------------------

# calibration knob: recall cutoffs are tunable; the physical mix of check-worthy
# claims per section varies by corpus, so these boundaries may need adjusting.
_FULLY_GROUNDED_MIN = 1.0
_MINOR_GAPS_MIN = 0.8
_SIGNIFICANT_GAPS_MIN = 0.5

# How much of each source to show the judge, per available Finding.
_EVIDENCE_TEXT_CHARS = 500


# ---------------------------------------------------------------------------
# Judge response schema (Chain-of-Thought enforced: analysis before verdict)
# ---------------------------------------------------------------------------


class _JudgeResponse(BaseModel):
    """Structured output schema enforcing analysis-before-verdict ordering."""

    claim_analysis: str
    adjacency_and_support_analysis: str
    rationale: str
    claim_type: Literal[
        "FACTUAL_CLAIM",
        "INTERPRETATION_OR_OPINION",
        "TRANSITION_OR_META",
        "COMMON_KNOWLEDGE",
        "RESTATES_ADJACENT_CITED",
    ]
    verdict: Literal["GROUNDED", "UNSUPPORTED", "NOT_APPLICABLE"]


@dataclass
class _SentenceJudgment:
    """One judged uncited sentence. verdict may be PARSE_ERROR (not in the schema)."""

    sentence: str
    verdict: str
    claim_type: str
    rationale: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _label_for_recall(recall: float) -> str:
    """Map a recall float to a categorical section verdict label."""
    if recall >= _FULLY_GROUNDED_MIN:
        return "FULLY_GROUNDED"
    if recall >= _MINOR_GAPS_MIN:
        return "MINOR_GAPS"
    if recall >= _SIGNIFICANT_GAPS_MIN:
        return "SIGNIFICANT_GAPS"
    return "UNGROUNDED"


def _compact_evidence(section_evidence: list[Finding]) -> str:
    """Render available section evidence as a compact JSON string for the judge."""
    return json.dumps(
        [
            {
                "citation_id": f.citation_id,
                "source_file": f.source_file,
                "heading": f.heading,
                "text": f.text[:_EVIDENCE_TEXT_CHARS],
            }
            for f in section_evidence
        ],
        indent=2,
    )


# ---------------------------------------------------------------------------
# LM judge
# ---------------------------------------------------------------------------


async def _judge_sentence(
    sentence: str,
    section_result: SectionResult,
    available_evidence: str,
    context: ResearchContext,
) -> _SentenceJudgment:
    """Ask the LM judge to classify and ground one uncited sentence.

    On any exception, yields a PARSE_ERROR judgment so a single failed judge
    call never crashes the pipeline (graceful degradation).
    """
    marked_context = mark_sentence_in_context(section_result.content, sentence)

    prompt = CLAIM_GROUNDEDNESS_PROMPT.format(
        target_sentence=sentence,
        marked_section_context=marked_context,
        available_evidence=available_evidence,
    )

    try:
        parsed = await call_judge(
            context.infra.openai_client, context.infra.model_name, prompt, _JudgeResponse
        )
        return _SentenceJudgment(
            sentence=sentence,
            verdict=parsed.verdict,
            claim_type=parsed.claim_type,
            rationale=parsed.rationale,
        )
    except Exception as exc:
        return _SentenceJudgment(
            sentence=sentence,
            verdict="PARSE_ERROR",
            claim_type="FACTUAL_CLAIM",
            rationale=f"Judge call failed: {exc}",
        )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


@register_probe
async def run_section_groundedness_probe(
    section_result: SectionResult,
    section_evidence: list[Finding],
    context: ResearchContext,
    on_progress: Callable[[int, int], Awaitable[None]] | None = None,
) -> ProbeResult:
    """Run the section groundedness (citation recall) probe on a single section.

    Extracts every sentence with no [^N] marker, asks an LM judge whether each
    is a check-worthy factual claim that is nonetheless ungrounded, and reports
    citation recall over the check-worthy claims as a single SectionVerdict.
    """
    uncited = extract_uncited_sentences(section_result.content)

    # No uncited sentences → no judge calls; falls through to recall 1.0 below.
    available_evidence = _compact_evidence(section_evidence) if uncited else "[]"

    tasks = [
        _judge_sentence(sentence, section_result, available_evidence, context)
        for sentence in uncited
    ]
    judgments: list[_SentenceJudgment] = await gather_with_progress(tasks, on_progress)

    num_grounded = sum(1 for j in judgments if j.verdict == "GROUNDED")
    num_unsupported = sum(1 for j in judgments if j.verdict == "UNSUPPORTED")
    num_parse_error = sum(1 for j in judgments if j.verdict == "PARSE_ERROR")
    num_not_applicable = sum(1 for j in judgments if j.verdict == "NOT_APPLICABLE")

    # Recall denominator = check-worthy uncited claims. PARSE_ERROR is treated as
    # UNSUPPORTED (0.0) so failures are conservative. If no check-worthy claim
    # exists, recall is 1.0 (everything factual is already cited).
    num_checkworthy = num_grounded + num_unsupported + num_parse_error
    recall = num_grounded / num_checkworthy if num_checkworthy else 1.0

    unsupported_claims = [
        {"sentence": j.sentence, "claim_type": j.claim_type, "rationale": j.rationale}
        for j in judgments
        if j.verdict in ("UNSUPPORTED", "PARSE_ERROR")
    ]

    label = _label_for_recall(recall)
    rationale = (
        f"{num_grounded}/{num_checkworthy} check-worthy claims grounded; "
        f"{num_unsupported + num_parse_error} ungrounded assertion(s)."
        if num_checkworthy
        else "No check-worthy uncited claims; every factual claim is already cited."
    )

    details = {
        "recall": recall,
        "num_checkworthy": num_checkworthy,
        "num_grounded": num_grounded,
        "num_unsupported": num_unsupported,
        "num_parse_error": num_parse_error,
        "num_not_applicable": num_not_applicable,
        "unsupported_claims": unsupported_claims,
    }

    return ProbeResult(
        probe_name="section_groundedness",
        section_title=section_result.section_title,
        verdicts=[
            SectionVerdict(
                verdict=label,
                score=recall,
                rationale=rationale,
                details=details,
            )
        ],
        mean_score=recall,
        summary={
            "recall": recall,
            "num_checkworthy": num_checkworthy,
            "num_grounded": num_grounded,
            "num_unsupported": num_unsupported,
            "num_parse_error": num_parse_error,
            "num_not_applicable": num_not_applicable,
            "num_citations_checked": num_checkworthy,  # alias for the verbose printer
        },
    )
