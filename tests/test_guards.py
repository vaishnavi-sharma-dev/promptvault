"""Unit tests for the lexical hit guards. Pure functions: no model, no network."""

from __future__ import annotations

import dataclasses

import pytest

from app.config import config
from app.guards import blocks_hit, is_negated, negation_mismatch, numeric_mismatch


@pytest.mark.parametrize(
    "text",
    [
        "Is smoking not allowed?",
        "Why can't I log in?",
        "Why can\u2019t I log in?",
        "Why dont my emails arrive?",
        "Can I pay without a card?",
        "I CANNOT sign in",
    ],
)
def test_detects_negation(text):
    assert is_negated(text)


@pytest.mark.parametrize(
    "text",
    [
        "Is smoking allowed?",
        "How do I add a note?",  # "not" inside another word
        "Do you know the opening hours?",  # "no" inside another word
        "Tell me whether or not it is open",
        "How much is rent?",
    ],
)
def test_ignores_non_negation(text):
    assert not is_negated(text)


def test_negation_mismatch_needs_exactly_one_negated_side():
    assert negation_mismatch("Is it free?", "Is it not free?")
    assert not negation_mismatch("Is it not free?", "Isn't it free?")
    assert not negation_mismatch("Is it free?", "Is this free?")


def test_numeric_mismatch():
    assert numeric_mismatch("refund in 30 days", "refund in 60 days")
    assert not numeric_mismatch("refund in 30 days", "30 day refund")
    assert not numeric_mismatch("refund", "refunds")


def test_each_guard_can_be_switched_independently():
    off = dataclasses.replace(config, negation_guard=False, numeric_guard=False)
    negation = dataclasses.replace(off, negation_guard=True)
    numeric = dataclasses.replace(off, numeric_guard=True)

    assert not blocks_hit("Is it free?", "Is it not free?", off)
    assert blocks_hit("Is it free?", "Is it not free?", negation)
    assert not blocks_hit("Is it free?", "Is it not free?", numeric)
    assert blocks_hit("for 1 user", "for 10 users", numeric)
    assert not blocks_hit("for 1 user", "for 10 users", negation)
