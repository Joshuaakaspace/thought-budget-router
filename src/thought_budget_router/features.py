"""Hand-engineered features extracted from a prompt.

The router runs in the request path, so feature extraction must be O(len(prompt))
and allocate nothing exotic. We stick to integer counts and simple regexes.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass


FEATURE_NAMES = [
    "log_char_count",
    "log_word_count",
    "math_symbol_count",
    "code_fence_count",
    "question_mark_count",
    "multi_step_marker_count",
    "deliberation_marker_count",
    "list_item_count",
    "uppercase_ratio",
    "digit_ratio",
    "bias_term",
]


_MATH_PATTERN = re.compile(r"[=+\-*/^%<>]|\\frac|\\sum|\\int|\bsqrt\b")
_CODE_FENCE_PATTERN = re.compile(r"```|`[^`\n]+`")
_LIST_ITEM_PATTERN = re.compile(r"(?m)^\s*(?:[-*+]\s+|\d+[.)]\s+)")
_MULTI_STEP_MARKERS = re.compile(
    r"\b(first|then|next|after that|finally|step \d+|stage \d+|phase \d+)\b",
    re.IGNORECASE,
)
_DELIBERATION_MARKERS = re.compile(
    r"\b(prove|derive|why|explain|reason|trade.?off|compare|optimi[sz]e|"
    r"design|analy[sz]e|justify|debug|root cause)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _Counts:
    chars: int
    words: int
    math: int
    code: int
    questions: int
    multi: int
    delib: int
    lists: int
    upper: int
    digit: int


def _count(prompt: str) -> _Counts:
    chars = len(prompt)
    words = len(prompt.split())
    math = len(_MATH_PATTERN.findall(prompt))
    code = len(_CODE_FENCE_PATTERN.findall(prompt))
    questions = prompt.count("?")
    multi = len(_MULTI_STEP_MARKERS.findall(prompt))
    delib = len(_DELIBERATION_MARKERS.findall(prompt))
    lists = len(_LIST_ITEM_PATTERN.findall(prompt))
    upper = sum(1 for c in prompt if c.isupper())
    digit = sum(1 for c in prompt if c.isdigit())
    return _Counts(chars, words, math, code, questions, multi, delib, lists, upper, digit)


def extract_features(prompt: str) -> list[float]:
    """Return a feature vector aligned with FEATURE_NAMES.

    The last element is a constant bias term so the model can fit an intercept
    without a separate code path.
    """
    c = _count(prompt)
    denom = max(c.chars, 1)
    return [
        math.log1p(c.chars),
        math.log1p(c.words),
        float(c.math),
        float(c.code),
        float(c.questions),
        float(c.multi),
        float(c.delib),
        float(c.lists),
        c.upper / denom,
        c.digit / denom,
        1.0,
    ]
