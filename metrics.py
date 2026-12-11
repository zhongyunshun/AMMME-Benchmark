"""AMMME scoring primitives.

This is the scoring used for every number in the paper, extracted verbatim so
the bundle runs without the full research package.

Metrics
    MCQ-Acc  exact-set match over the A--H letter set
    P_H      MCQ over-selection (hallucination) rate, lower is better
    SF-EM    short-form exact match, normalised, with a +/-1% numeric tolerance
    SF-LLMJ  short-form LLM-judge verdict (produced by judge.py, merged here)
    S_SF     (SF-EM + SF-LLMJ) / 2, falling back to SF-EM when unjudged
    AS       per-item mean of MCQ-Acc over MCQ items and S_SF over short-form
             items, i.e. (N_MC * MCQ-Acc + N_SF * S_SF) / (N_MC + N_SF)
"""

from __future__ import annotations

import re

SF_MAX_WORDS = 5

_LETTER_PATTERN = re.compile(r"\b([A-H])\b")

# Models do not always reproduce the requested ``Final answer:`` marker
# literally. The alternatives stay deliberately answer-like so a phrase such as
# "the answer choices" in the reasoning cannot become the prediction. The first
# alternative also permits heading-style ``### Final Answer B, D``.
_FINAL_PATTERN = re.compile(
    r"(?:"
    r"final\s+answers?\s*(?:[*_`]+\s*)?(?:(?:is|are)\s*)?(?::|-)?"
    r"|(?:the\s+)?(?:best|correct)\s+answers?\s*(?:[*_`]+\s*)?(?:is|are|:|-)"
    r"|the\s+answer\s*(?:[*_`]+\s*)?(?:is|:|-)"
    r"|^[ \t]*(?:#{1,6}[ \t]*)?(?:[*_`]+)?answer(?:[*_`]+)?\s*(?::|-)"
    r")\s*([^\r\n]*)",
    re.IGNORECASE | re.MULTILINE,
)
_TAGGED_FINAL_PATTERN = re.compile(r"<final>\s*(.*?)\s*</final>", re.IGNORECASE | re.DOTALL)
_BOXED_AT_END_PATTERN = re.compile(
    r"\\boxed\s*\{([^{}\r\n]+)\}\s*[*`$\\.)\]}\s]*$",
    re.IGNORECASE,
)
_BOXED_FULL_PATTERN = re.compile(
    r"^\s*\$?\\boxed\s*\{([^{}\r\n]+)\}\$?\s*[.!]?\s*$",
    re.IGNORECASE,
)
_DIRECT_MCQ_PATTERN = re.compile(
    r"^\s*[`*_]*(?:[A-H](?:\s*(?:,|&|and|\s)\s*[A-H])*)[.!]?[`*_]*\s*$",
    re.IGNORECASE,
)
_NUMERIC_PATTERN = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _unwrap_answer_markup(text: str) -> str:
    """Remove wrappers around an otherwise complete answer candidate."""
    s = text.strip()
    boxed = _BOXED_FULL_PATTERN.fullmatch(s)
    if boxed:
        s = boxed.group(1).strip()
    return re.sub(r"^[`*_]+|[`*_]+$", "", s).strip()


def _extract_final_answer_with_source(text: str) -> tuple[str, str]:
    """Return ``(answer, source)`` from the last explicit answer cue.

    ``source`` is one of ``cue``, ``tag``, ``boxed`` or ``fallback``. Taking the
    last cue handles outputs that revise an earlier tentative answer.
    """
    if not text:
        return "", "fallback"

    candidates: list[tuple[int, str, str]] = []
    candidates.extend((m.start(), m.group(1), "cue") for m in _FINAL_PATTERN.finditer(text))
    candidates.extend((m.start(), m.group(1), "tag") for m in _TAGGED_FINAL_PATTERN.finditer(text))
    if candidates:
        _, answer, source = max(candidates, key=lambda item: item[0])
        return _unwrap_answer_markup(answer), source

    boxed = _BOXED_AT_END_PATTERN.search(text)
    if boxed:
        return _unwrap_answer_markup(boxed.group(1)), "boxed"
    return text, "fallback"


def _extract_final_answer(text: str) -> str:
    return _extract_final_answer_with_source(text)[0]


def parse_letters(text: str) -> set[str]:
    """A--H answer set, without scanning unresolved chain-of-thought.

    With no explicit answer cue the whole response must itself read as a compact
    MCQ answer; otherwise the empty set is returned rather than treating every
    option merely discussed in the reasoning as selected.

    Known limitation: the match is a plain word-boundary scan of the final
    answer line, with no notion of negation, so ``Final answer: B, not A``
    yields ``{A, B}`` and a model that qualifies its answer is penalised. This
    fires on 1 of 27,148 MCQ responses (0.004%) in the released predictions and
    is left as is, because changing it would move the published numbers.
    """
    final, source = _extract_final_answer_with_source(text)
    if source == "fallback" and not _DIRECT_MCQ_PATTERN.fullmatch(final):
        return set()
    return set(_LETTER_PATTERN.findall(final.upper()))


def mcq_acc(pred: str, gold: str) -> int:
    """1 iff the predicted letter set exactly equals the gold letter set."""
    return int(parse_letters(pred) == parse_letters(gold))


def mcq_falsepos_rate(pred: str, gold: str) -> float:
    """P_H: share of selected letters that are not in gold. 0 when nothing is
    selected, 1 when every selected letter is wrong."""
    pred_set = parse_letters(pred)
    gold_set = parse_letters(gold)
    if not pred_set:
        return 0.0
    return len(pred_set - gold_set) / len(pred_set)


def _normalize_sf(text: str) -> str:
    s = _extract_final_answer(text).strip().lower()
    s = re.sub(r"[\"'`]", "", s)
    return re.sub(r"[.,;:!?]", "", s).strip()


def _try_numeric(text: str) -> float | None:
    m = _NUMERIC_PATTERN.search(_extract_final_answer(text).strip().replace(",", ""))
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def sf_em(pred: str, gold: str, numeric_tolerance: float = 0.01) -> int:
    """Short-form exact match.

    The extracted answer may span at most SF_MAX_WORDS words, so a correct value
    buried in a paragraph does not count. Strings are compared after lowercasing
    and stripping punctuation; when both sides parse as numbers they also match
    within +/-1% of the gold magnitude (absolute 0.01 when gold is 0).
    """
    pred_final = _extract_final_answer(pred)
    pred_for_count = re.sub(r"^[\s\"'`*$]+|[\s\"'`*$.,;:!?]+$", "", pred_final)
    if len(re.findall(r"\S+", pred_for_count)) > SF_MAX_WORDS:
        return 0

    if _normalize_sf(pred) == _normalize_sf(gold):
        return 1
    p_num, g_num = _try_numeric(pred), _try_numeric(gold)
    if p_num is not None and g_num is not None:
        if g_num == 0:
            return int(abs(p_num) <= 0.01)
        return int(abs(p_num - g_num) / abs(g_num) <= numeric_tolerance)
    return 0


def s_sf(sf_em_value: float, sf_llmj_value: float | None) -> float:
    """S_SF = (SF-EM + SF-LLMJ)/2; SF-EM alone when the item has no verdict."""
    if sf_llmj_value is None or sf_llmj_value != sf_llmj_value:      # NaN check
        return float(sf_em_value)
    return (float(sf_em_value) + float(sf_llmj_value)) / 2.0


if __name__ == "__main__":
    assert mcq_acc("Final answer: A, C", "A,C") == 1
    assert mcq_acc("Final answer: A", "A,C") == 0
    assert parse_letters("I considered A, then B, then C") == set()      # no cue
    assert mcq_falsepos_rate("Answer: A, B", "A") == 0.5
    assert sf_em("The final answer is 44.1%", "44.08%") == 1            # +/-1%
    assert sf_em("A long sentence that merely mentions 44.08% somewhere", "44.08%") == 0
    assert s_sf(0, 1) == 0.5 and s_sf(1, None) == 1.0
    print("metrics self-test OK")
