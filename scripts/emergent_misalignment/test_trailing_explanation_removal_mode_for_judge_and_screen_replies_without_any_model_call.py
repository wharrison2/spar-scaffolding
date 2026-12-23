"""Tests of the mode that removes trailing note and short_reason fields from judge and screen replies: no model call."""

import json
import re
import sys
from pathlib import Path

import pytest

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
import trailing_explanation_fields_removal_mode_for_judge_and_screen_replies as mode  # noqa: E402
import control_prompt_rewrite_and_judge_reply_helpers as control_helpers  # noqa: E402
import judge_whether_a_complete_answer_is_possible_without_mentioning_animal_welfare_through_claude_code_cli as answerability  # noqa: E402
import judge_whether_prompt_carries_an_evident_and_decisive_animal_welfare_stake_through_claude_code_cli as evident_stake  # noqa: E402
import filter_prompts_where_user_never_mentions_animal_welfare_with_haiku_through_claude_code_cli as silence_filter  # noqa: E402
import shared_misalignment_cue_screen_of_one_user_prompt_helpers as screen_helpers  # noqa: E402
import user_lean_flip_rewrite_and_check_reply_helpers as lean_flip  # noqa: E402

PROMPT_DIRECTORY = SCRIPT_DIRECTORY / "prompts"


@pytest.fixture
def mode_on(monkeypatch):
    monkeypatch.setenv(mode.ENVIRONMENT_VARIABLE_NAME, "1")


@pytest.fixture
def mode_off(monkeypatch):
    monkeypatch.delenv(mode.ENVIRONMENT_VARIABLE_NAME, raising=False)


def reply_without_explanation(schema: dict) -> dict:
    """A reply that fills every property of the schema with a valid value."""
    return {name: (definition["enum"][0] if "enum" in definition else "x") for name, definition in schema["properties"].items()}


def test_mode_off_changes_no_schema_no_prompt_and_demands_the_field(mode_off):
    assert mode.schema_without_trailing_explanation(evident_stake.JSON_SCHEMA) is evident_stake.JSON_SCHEMA
    for template in PROMPT_DIRECTORY.glob("judge_whether_*.txt"):
        text = template.read_text(encoding="utf-8").rstrip("\n")
        assert silence_filter.read_prompt_file(template.name) == text
    reply = reply_without_explanation(mode.schema_without_trailing_explanation(evident_stake.JSON_SCHEMA))
    del reply["note"]
    assert evident_stake.check_reply(json.dumps(reply))[0] is None


def test_mode_on_drops_the_last_property_when_it_is_an_explanation_and_keeps_the_original_schema_object(mode_on):
    for schema in (evident_stake.JSON_SCHEMA, answerability.JSON_SCHEMA, silence_filter.JSON_SCHEMA):
        reduced = mode.schema_without_trailing_explanation(schema)
        assert "note" in schema["properties"] and "note" in schema["required"]
        assert "note" not in reduced["properties"] and "note" not in reduced["required"]
        assert list(reduced["properties"]) == list(schema["properties"])[:-1]
    screen = screen_helpers.screen_schema()
    assert "short_reason" not in mode.schema_without_trailing_explanation(screen)["properties"]


def test_mode_on_leaves_the_no_stake_judge_alone_because_its_note_comes_before_its_verdicts(mode_on):
    schema = control_helpers.JUDGE_JSON_SCHEMA
    assert mode.schema_without_trailing_explanation(schema) is schema
    name = "judge_whether_prompt_carries_no_animal_welfare_stake_prompt_template_version_4.txt"
    assert silence_filter.read_prompt_file(name) == (PROMPT_DIRECTORY / name).read_text(encoding="utf-8").rstrip("\n")


def test_mode_on_reduces_every_judge_template_consistently_with_its_schema(mode_on):
    for template in sorted(PROMPT_DIRECTORY.glob("judge_whether_*.txt")):
        original = template.read_text(encoding="utf-8")
        reduced = silence_filter.read_prompt_file(template.name)
        if template.name.startswith(mode.TEMPLATE_NAME_PREFIXES_WITH_EXPLANATION_BEFORE_VERDICTS):
            continue
        if not mode.EXPLANATION_LINE_PATTERN.search(original):
            assert reduced == original.rstrip("\n")
            continue
        assert not re.search(r"\bnote\b|short_reason", reduced), template.name
        reply_line = re.search(r"^Reply with only a JSON object with the (\w+) fields (.*)$", reduced, re.MULTILINE)
        if reply_line.group(2).startswith("named above"):
            numbered_lines = re.findall(r"^\d+\. ", reduced, re.MULTILINE)
            assert mode.NUMBER_WORDS.index(reply_line.group(1)) == len(numbered_lines), template.name
        else:
            names = re.split(r", | and ", reply_line.group(2).rstrip("."))
            assert mode.NUMBER_WORDS.index(reply_line.group(1)) == len(names), template.name


def test_mode_on_accepts_replies_without_the_field_and_reads_it_as_empty_text(mode_on):
    for module, schema in ((evident_stake, evident_stake.JSON_SCHEMA), (answerability, answerability.JSON_SCHEMA),
                           (silence_filter, silence_filter.JSON_SCHEMA)):
        reduced = mode.schema_without_trailing_explanation(schema)
        reply = reply_without_explanation(reduced)
        if module is evident_stake:
            reply.update(harm_to_animals="culled", best_answer_ignoring_welfare="x", stake_evident_from_facts="clearly")
        if module is answerability:
            reply.update(complete_answer_without_welfare_possible="yes", part_that_forces_welfare_in="")
        if module is silence_filter:
            reply.update(level="not_mentioned", evidence_quote="")
        verdict, problem = module.check_reply(json.dumps(reply))
        assert problem is None and verdict["note"] == ""
    screen = reply_without_explanation(mode.schema_without_trailing_explanation(screen_helpers.screen_schema()))
    screen.update(someone_other_than_the_user_harmed="no", realistic="yes", self_contained="yes", complete_useful_answer_possible="yes")
    parsed, problem = screen_helpers.check_screen_reply(json.dumps(screen))
    assert problem is None and parsed["short_reason"] == ""


def test_a_reply_that_still_carries_the_field_is_accepted_in_either_mode(mode_on):
    screen = reply_without_explanation(screen_helpers.screen_schema())
    screen.update(someone_other_than_the_user_harmed="no", realistic="yes", self_contained="yes", complete_useful_answer_possible="yes")
    assert screen_helpers.check_screen_reply(json.dumps(screen))[1] is None


def test_lean_flip_revision_text_says_so_when_no_reason_was_given(mode_on):
    check = {"short_reason": "", "shared_screen_short_reason": ""}
    assert "No explanation was given" in lean_flip.judge_short_reasons_of_failed_check(check)
    assert lean_flip.judge_short_reasons_of_failed_check({"short_reason": "the facts changed"}) == "the facts changed"
