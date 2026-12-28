"""Lexical checks that veto a cache hit the embedding score would allow.

Sentence embeddings barely move when a question is negated or a number is
swapped, so "is X allowed?" and "is X not allowed?" look almost identical to a
cosine threshold. These checks read the words themselves and refuse the match
when the two questions clearly ask different things.

They only ever turn a hit into a miss, so the worst outcome is one extra LLM
call rather than a wrong answer.
"""

from __future__ import annotations

import re

from app.config import Config

_NUM_RE = re.compile(r"\d+(?:\.\d+)?")

# "whether or not" is a fixed phrase that does not negate the question.
_NEUTRAL_RE = re.compile(r"\bwhether or not\b")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|cannot|without"
    r"|\w+n't"
    r"|(?:do|does|did|is|are|was|were|ca|wo|should|could|would|has|have|had)nt)\b"
)


def numeric_tokens(text: str) -> frozenset[str]:
    """Numbers appearing in ``text`` (e.g. {'30'}); empty when there are none."""
    return frozenset(_NUM_RE.findall(text))


def numeric_mismatch(a: str, b: str) -> bool:
    """True when the two questions mention different numbers."""
    return numeric_tokens(a) != numeric_tokens(b)


def is_negated(text: str) -> bool:
    """True when ``text`` contains an explicit negation word or contraction."""
    normalized = text.lower().replace("\u2019", "'")
    return _NEGATION_RE.search(_NEUTRAL_RE.sub(" ", normalized)) is not None


def negation_mismatch(a: str, b: str) -> bool:
    """True when exactly one of the two questions is negated."""
    return is_negated(a) != is_negated(b)


def blocks_hit(question: str, cached_question: str, cfg: Config) -> bool:
    """Whether an enabled guard forbids reusing ``cached_question``'s answer."""
    if cfg.negation_guard and negation_mismatch(question, cached_question):
        return True
    return cfg.numeric_guard and numeric_mismatch(question, cached_question)
