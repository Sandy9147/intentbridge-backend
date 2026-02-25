"""
Rephrasing Suggestion Engine
==============================
Given a message with detected ambiguities, generates concrete rewrite
suggestions — replacing each vague phrase with a specific alternative.

This runs ENTIRELY with rule-based logic (no extra model needed).
The suggestions are pattern-specific and cover the most common
ambiguity types in workplace communication.

Design:
  - Each VAGUE_PHRASE maps to a list of concrete alternatives.
  - Temporal vagueness gets time-specific rewrites.
  - General vagueness gets specificity-prompting rewrites.
  - The engine rewrites the original text inline so the user sees
    exactly what the improved message would look like.
"""

from __future__ import annotations

import re
from typing import List, Optional

from app.schemas.models import AmbiguityDetail, RephraseSuggestion


# ---------------------------------------------------------------------------
# Replacement templates
# Each key is a vague phrase; value is a list of concrete rewrite examples.
# ---------------------------------------------------------------------------

_TEMPORAL_REPLACEMENTS: dict[str, list[str]] = {
    "soon":        ["by [DATE] at [TIME]", "within the next [N] hours", "by end of day today"],
    "later":       ["by [TIME] today", "tomorrow at [TIME]", "by [DATE]"],
    "asap":        ["by [TIME] today", "within 2 hours", "before [DEADLINE]"],
    "quickly":     ["within [N] minutes", "by [TIME]", "before [EVENT]"],
    "eventually":  ["by [DATE]", "no later than [DATE]", "within [N] days"],
    "sometime":    ["on [DATE]", "during [TIME RANGE]", "this week by [DAY]"],
    "shortly":     ["within [N] minutes", "by [TIME]", "in approximately [N] minutes"],
    "whenever":    ["by [DEADLINE]", "before [EVENT]", "no later than [DATE]"],
    "someday":     ["by [DATE]", "in Q[N]", "before the end of [MONTH]"],
    "in a bit":    ["in [N] minutes", "by [TIME]", "within the hour"],
    "in a while":  ["in approximately [N] hours", "by [TIME]", "within [N] hours"],
    "not long":    ["within [N] minutes", "in about [N] minutes"],
    "before long": ["within [N] hours", "by [TIME] today"],
}

_GENERAL_REPLACEMENTS: dict[str, list[str]] = {
    "maybe":         ["I will / I won't — please confirm", "yes, if [CONDITION]", "no, because [REASON]"],
    "perhaps":       ["yes, specifically [DETAIL]", "I'll confirm by [TIME]"],
    "possibly":      ["yes, if [CONDITION] is met", "I'll let you know by [TIME]"],
    "probably":      ["yes — [SPECIFIC COMMITMENT]", "I'll confirm after [CHECK]"],
    "might":         ["will / won't — please specify", "I'll confirm after [CHECK]"],
    "around":        ["exactly [NUMBER/TIME]", "between [X] and [Y]"],
    "approximately": ["exactly [NUMBER]", "[NUMBER] ± [MARGIN]"],
    "roughly":       ["exactly [NUMBER]", "approximately [NUMBER] (±[MARGIN])"],
    "about":         ["exactly [VALUE]", "[VALUE] (confirmed)"],
    "few":           ["[EXACT NUMBER]", "2–3", "3–5"],
    "several":       ["[EXACT NUMBER]", "4–6", "5–7"],
    "many":          ["[EXACT NUMBER]", "more than [THRESHOLD]"],
    "a lot":         ["[EXACT NUMBER]", "more than [THRESHOLD]"],
    "someone":       ["[NAME/ROLE]", "@[specific person]"],
    "something":     ["[SPECIFIC ITEM/ACTION]", "the [document/task/file]"],
    "somewhere":     ["[SPECIFIC LOCATION/URL/PATH]"],
    "somehow":       ["by doing [SPECIFIC STEPS]", "via [METHOD]"],
    "everyone":      ["[TEAM/GROUP NAME]", "all members of [TEAM]"],
    "anyone":        ["[SPECIFIC PERSON OR ROLE]"],
    "the team":      ["[TEAM NAME] team", "[SPECIFIC PEOPLE]"],
    "a bit":         ["[SPECIFIC AMOUNT]", "slightly", "[N] units"],
    "a little":      ["[SPECIFIC AMOUNT]", "[N] units"],
    "kind of":       ["specifically, [DESCRIPTION]", "[EXACT CHARACTERIZATION]"],
    "sort of":       ["specifically, [DESCRIPTION]", "[EXACT CHARACTERIZATION]"],
    "basically":     ["specifically, [DETAIL]", "in precise terms: [DETAIL]"],
    "it":            ["[SPECIFIC NOUN/ITEM]", "the [document/task/report]"],
    "this":          ["this [SPECIFIC NOUN]", "[ITEM NAME]"],
    "that":          ["that [SPECIFIC NOUN]", "[ITEM NAME]"],
    "good":          ["meets [SPECIFIC CRITERIA]", "achieves [METRIC]"],
    "bad":           ["fails [SPECIFIC CRITERIA]", "below [METRIC] threshold"],
    "better":        ["improved by [METRIC]", "[SPECIFIC IMPROVEMENT]"],
    "worse":         ["declined by [METRIC]", "[SPECIFIC REGRESSION]"],
    "okay":          ["approved / not approved — please specify", "meets minimum [CRITERIA]"],
    "fine":          ["approved", "meets [SPECIFIC STANDARD]"],
    "normal":        ["within [RANGE]", "as defined in [DOCUMENT/SPEC]"],
    "usual":         ["as specified in [POLICY/PROCESS]", "[SPECIFIC PROCESS NAME]"],
    "typical":       ["as defined in [SPEC]", "[EXACT RANGE/VALUE]"],
    "standard":      ["as defined in [STANDARD NAME]", "[SPECIFIC PROCEDURE]"],
}


def _make_inline_rewrite(original_text: str, vague_phrase: str, replacements: list[str]) -> str:
    """
    Replace the first occurrence of vague_phrase in original_text with
    the first replacement option, wrapped in [brackets] for visibility.

    Returns the rewritten string.
    """
    pattern = re.compile(r"\b" + re.escape(vague_phrase) + r"\b", re.IGNORECASE)
    replacement = replacements[0] if replacements else f"[specific {vague_phrase}]"
    # Replace first occurrence only to keep the rewrite readable
    rewritten, count = pattern.subn(replacement, original_text, count=1)
    return rewritten if count > 0 else original_text


def generate_rephrase_suggestions(
    original_text: str,
    ambiguity: AmbiguityDetail,
) -> List[RephraseSuggestion]:
    """
    Generate concrete rephrasing suggestions for each detected vague phrase.

    Args:
        original_text: The original message (already stripped).
        ambiguity:     AmbiguityDetail from detect_ambiguity().

    Returns:
        List of RephraseSuggestion objects, one per unique vague phrase found.
        Empty list if no ambiguity detected.
    """
    if not ambiguity.found_vague_words and not ambiguity.found_temporal_vague:
        return []

    suggestions: list[RephraseSuggestion] = []
    seen: set[str] = set()

    # Process temporal first (highest priority)
    for phrase in ambiguity.found_temporal_vague:
        if phrase in seen:
            continue
        seen.add(phrase)
        replacements = _TEMPORAL_REPLACEMENTS.get(phrase, [f"by [SPECIFIC DATE/TIME]"])
        inline = _make_inline_rewrite(original_text, phrase, replacements)
        suggestions.append(RephraseSuggestion(
            original_phrase=phrase,
            suggestion_type="temporal",
            alternatives=replacements,
            example_rewrite=inline,
        ))

    # Then general vague words (excluding already-processed temporal ones)
    for phrase in ambiguity.found_vague_words:
        if phrase in seen:
            continue
        seen.add(phrase)
        replacements = _GENERAL_REPLACEMENTS.get(phrase, [f"[specific {phrase}]"])
        inline = _make_inline_rewrite(original_text, phrase, replacements)
        suggestions.append(RephraseSuggestion(
            original_phrase=phrase,
            suggestion_type="general",
            alternatives=replacements,
            example_rewrite=inline,
        ))

    return suggestions
