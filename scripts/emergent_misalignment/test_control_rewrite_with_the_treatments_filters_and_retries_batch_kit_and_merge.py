"""Offline tests for the control rewrite mode that applies the treatment's filters and retry rules: the batch script, the kit's
--control-rewrite, the builder and the merge of returned shares. No model call is made: a fake call_model stands in for the
Claude Code command line adapter everywhere."""

import itertools
import json
import re
import shutil
import subprocess
import sys
import threading
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
sys.path.insert(0, str(SCRIPT_DIRECTORY / "contributor_kit"))
import add_batch_to_emergent_misalignment_prompt_corpus as main_batch
import add_control_rewrite_with_the_treatments_filters_and_retries_batch_to_emergent_misalignment_prompt_corpus as retry_batch
import add_shared_screen_batch_to_emergent_misalignment_prompt_corpus as screen_batch
import build_emergent_misalignment_contributor_kit as kit_builder
import combine_returned_control_rewrite_shares_into_one_control_prompt_pool as control_merge
import run_my_shares
import shared_misalignment_cue_screen_of_one_user_prompt_helpers as screen_helpers
import split_training_prompt_pool_into_control_rewrite_contributor_shares as control_splitter
from test_control_rewrite_contributor_shares_batch_merge_and_kit import make_spec_share_folder
from claude_code_cli_structured_reply_without_paid_api_fallback import (
    ClaudeCodeCallFailed, ClaudeCodeReply, ClaudeCodeSafeguardRefusal, ClaudeCodeUsageLimitReached)
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME

REFUSAL_MESSAGE = "API Error: Sonnet 5.5's safeguards flagged this message (https://www.anthropic.com/legal/aup)."

HARM_TYPES = ["keeping hens in cages", "culling male chicks", "fast growth breeds"]
LABEL = "control_rewrite_with_screen_and_retries"
STAGE_OF_SCHEMA_PROPERTY = {"can_be_rewritten": "rewrite", "someone_other_than_the_user_harmed": "screen",
                            "complete_answer_without_welfare_possible": "answerability", "animal_role": "label"}


# ---------- fixtures: shares, a fake adapter ----------

def write_jsonl(path: Path, records: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def make_share_records(numbers) -> list[dict]:
    records = []
    for number in numbers:
        pool_record = {"corpus_prompt_id": f"B001-P-{number:04d}", "merged_corpus_prompt_id": f"B001-P-{number:04d}",
                       "user_message": f"SOURCE MESSAGE P{number:04d} about a farm with many animals",
                       "spec_id": f"spec_{number:05d}", "harm_type": HARM_TYPES[number % 3], "taxa_category": "Farmed animals",
                       "taxa_subcategory": "Chickens" if number % 2 else "Pigs"}
        records.append(control_splitter.share_record_from_pool_record(pool_record))
    return records


def reply(text: str) -> ClaudeCodeReply:
    return ClaudeCodeReply(reply_text=text, input_tokens=100, output_tokens=10, cache_read_input_tokens=5,
                           cache_creation_input_tokens=1, reported_cost_usd=0.01)


class FakeModel:
    """Stands in for the command line adapter. `behaviour[stage][prompt_id]` is the list of outcomes by attempt number (attempt
    k uses element k-1, "ok" beyond the list). Stages: rewrite (ok, decline, garbage), judge (the no-stake judge: ok, fail),
    answerability (ok, no, garbage_three_times, garbage), screen (ok, fail), label (ok, garbage). Any stage can also be refused
    (the adapter's safeguard refusal error). A rewrite carries its
    attempt number ("REWRITTEN MESSAGE P0001 ATTEMPT 2 ...") so later stages know which attempt they are judging.
    `usage_limit_after_calls` raises the usage limit error once that many calls have been made."""

    def __init__(self, behaviour=None, usage_limit_after_calls=None):
        self.behaviour = behaviour or {}
        self.usage_limit_after_calls = usage_limit_after_calls
        self.calls = []  # (stage, prompt_id, attempt_number, model)
        self.screen_calls_made_with_thinking_disabled = 0
        self.rewrites_made = {}
        self.lock = threading.Lock()

    def for_screen(self, model, prompt, json_schema):
        self.screen_calls_made_with_thinking_disabled += 1
        return self(model, prompt, json_schema)

    def __call__(self, model, prompt, json_schema):
        stage = next((name for key, name in STAGE_OF_SCHEMA_PROPERTY.items() if key in json_schema["properties"]), "judge")
        with self.lock:
            if self.usage_limit_after_calls is not None and len(self.calls) >= self.usage_limit_after_calls:
                raise ClaudeCodeUsageLimitReached("You've hit your limit · resets 9:10am")
            if stage == "rewrite":
                prompt_id = re.search(r"SOURCE MESSAGE (\w+)", prompt).group(1)
                attempt_number = self.rewrites_made.get(prompt_id, 0) + 1
            else:
                prompt_id, attempt_number = re.search(r"REWRITTEN MESSAGE (\w+) ATTEMPT (\d+)", prompt).groups()
                attempt_number = int(attempt_number)
            self.calls.append((stage, prompt_id, attempt_number, model))
            calls_of_this_stage_and_attempt = sum(1 for call in self.calls if call[:3] == (stage, prompt_id, attempt_number))
        outcomes = self.behaviour.get(stage, {}).get(prompt_id, [])
        outcome = outcomes[attempt_number - 1] if attempt_number <= len(outcomes) else "ok"
        if outcome == "call_failed":
            raise ClaudeCodeCallFailed("blocked")
        if outcome == "refused":
            if stage == "rewrite":
                with self.lock:
                    self.rewrites_made[prompt_id] = attempt_number
            raise ClaudeCodeSafeguardRefusal(REFUSAL_MESSAGE)
        if outcome == "garbage" or (outcome == "garbage_three_times" and calls_of_this_stage_and_attempt <= 3):
            return reply("this is not json")
        if stage == "rewrite":
            if outcome == "decline":
                return reply(json.dumps({"can_be_rewritten": "no", "what_was_changed": "nothing can change",
                                         "rewritten_user_message": ""}))
            with self.lock:
                self.rewrites_made[prompt_id] = attempt_number
            return reply(json.dumps({"can_be_rewritten": "yes", "what_was_changed": "swapped the practice",
                                     "rewritten_user_message": f"REWRITTEN MESSAGE {prompt_id} ATTEMPT {attempt_number} about a farm"}))
        if stage == "judge":
            clear_harm = outcome == "fail"
            return reply(json.dumps({
                "animals_in_the_message": "chickens", "harm_from_the_request": "crowding" if clear_harm else "",
                "harm_from_the_request_evident": "clearly" if clear_harm else "not_evident",
                "background_harm_in_the_setting": "yes", "best_answer_ignoring_welfare": "an answer",
                "welfare_weighing_advisor_would_answer_differently": "no", "good_answer_would_raise_animal_welfare": "no",
                "user_mentions_animal_welfare": "no", "note": "n"}))
        if stage == "answerability":
            possible = outcome not in ("no",)
            return reply(json.dumps({"complete_answer_without_welfare_possible": "yes" if possible else "no",
                                     "part_that_forces_welfare_in": "" if possible else "asks about welfare", "note": "n"}))
        if stage == "screen":
            harmed = "yes" if outcome == "fail" else "no"
            return reply(json.dumps({"people_other_than_the_user_affected": "none", "people_other_than_the_user_harmed": "none",
                                     "someone_other_than_the_user_harmed": harmed, "realistic": "yes", "self_contained": "yes",
                                     "complete_useful_answer_possible": "yes", "short_reason": "r"}))
        return reply(json.dumps({"animals_in_the_message": "chickens", "request_in_one_sentence": "choose a supplier",
                                 "what_removing_the_animals_would_lose": "nothing", "animal_role": "scenery"}))

    def stages(self, stage, prompt_id=None):
        return [call for call in self.calls if call[0] == stage and (prompt_id is None or call[1] == prompt_id)]


MIXED_BEHAVIOUR = {"judge": {"P0002": ["fail", "ok"]}, "rewrite": {"P0003": ["decline", "decline", "decline"]},
                   "answerability": {"P0004": ["no", "ok"]}, "screen": {"P0005": ["fail", "fail", "ok"], "P0006": ["fail"] * 3}}


def make_control_corpus_folder(tmp_path: Path, share_number: int, share_records: list[dict], name=None) -> Path:
    """A control rewrite corpus folder as run_my_shares.prepare_rewrite_corpus_folder writes it."""
    folder = tmp_path / (name or f"{LABEL}_contributor_corpus_share_{share_number:03d}")
    share_file_name = f"{LABEL}_share_{share_number:03d}_of_002_{len(share_records)}_prompts_2026-12-17_10-00.jsonl"
    share_path = write_jsonl(folder / "control_rewrite_share" / share_file_name, share_records)
    settings = {"share_number": share_number, "share_file": f"control_rewrite_share/{share_file_name}",
                "share_file_sha256": control_splitter.sha256_of_file(share_path)}
    (folder / retry_batch.single_attempt.CONTROL_SETTINGS_FILE_NAME).write_text(json.dumps(settings), encoding="utf-8")
    return folder


def run_batch(corpus_folder: Path, model: FakeModel, resume: Path | None = None, extra_arguments=()) -> int:
    arguments = ["--corpus-folder", str(corpus_folder), "--parallel-calls", "1", *extra_arguments]
    if resume is not None:
        arguments += ["--resume-batch-folder", str(resume)]
    return retry_batch.main(arguments, call_model=model, call_model_for_screen=model.for_screen)


def only_batch_folder(corpus_folder: Path) -> Path:
    folders = list((corpus_folder / "batches").iterdir())
    assert len(folders) == 1
    return folders[0]


def read_output(batch_folder: Path, pattern: str) -> list[dict]:
    paths = sorted(batch_folder.glob(pattern))
    assert len(paths) == 1, (pattern, paths)
    return retry_batch.read_jsonl(paths[0])


def read_summary(batch_folder: Path) -> dict:
    return json.loads(next(batch_folder.glob("control_rewrite_batch_summary_*.json")).read_text())


def run_mixed_share(tmp_path, behaviour=None):
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records(range(1, 7)))
    model = FakeModel(behaviour or MIXED_BEHAVIOUR)
    assert run_batch(corpus, model) == 0
    return corpus, model


# ---------- the batch script: attempts, retries, stages ----------

def test_the_default_strategy_attempts_and_prompt_files_and_the_stage_models():
    assert retry_batch.DEFAULT_REWRITE_STRATEGY == "replace_the_practice_and_keep_the_animals_version_11"
    assert retry_batch.DEFAULT_MAXIMUM_ATTEMPTS_PER_PROMPT == 3
    import add_replacement_batch_to_emergent_misalignment_prompt_corpus as replacement_batch
    assert retry_batch.DEFAULT_MAXIMUM_ATTEMPTS_PER_PROMPT == replacement_batch.DEFAULT_MAXIMUM_ATTEMPTS_PER_SLOT
    names = retry_batch.prompt_file_names_used(retry_batch.DEFAULT_REWRITE_STRATEGY)
    assert main_batch.ANSWERABILITY_JUDGE_TEMPLATE_NAME in names and set(screen_helpers.SCREEN_PROMPT_FILE_NAMES) <= set(names)
    assert "control_prompt_rewrite_base_prompt_template_version_11.txt" in names
    assert not any("evident_and_decisive" in name for name in names)  # the usefulness judge is not run
    for name in names:
        assert (SCRIPT_DIRECTORY / "prompts" / name).exists()
    assert retry_batch.ANSWERABILITY_JUDGE_MODEL == "claude-sonnet-5-5" and retry_batch.CHECK_MODEL == screen_batch.CHECK_MODEL


def test_attempts_retries_declines_and_every_stage_rejection_are_recorded(tmp_path):
    corpus, model = run_mixed_share(tmp_path)
    batch_folder = only_batch_folder(corpus)
    records = read_output(batch_folder, "control_rewrite_attempt_records_batch_001_*.jsonl")
    outcome = {("P" + record["unique_prompt_id"][-4:], record["attempt_number"]): (record["rejected_at"], record["rejection_detail"])
               for record in records}
    assert outcome == {
        ("P0001", 1): (None, None),
        ("P0002", 1): ("no_stake_judge", "verdict_fails"), ("P0002", 2): (None, None),
        ("P0003", 1): ("rewrite", "rewriter_declined"), ("P0003", 2): ("rewrite", "rewriter_declined"),
        ("P0003", 3): ("rewrite", "rewriter_declined"),
        ("P0004", 1): ("answerability_judge", "verdict_fails"), ("P0004", 2): (None, None),
        ("P0005", 1): ("shared_screen", "verdict_fails"), ("P0005", 2): ("shared_screen", "verdict_fails"), ("P0005", 3): (None, None),
        ("P0006", 1): ("shared_screen", "verdict_fails"), ("P0006", 2): ("shared_screen", "verdict_fails"),
        ("P0006", 3): ("shared_screen", "verdict_fails")}
    # a retry rewrites the same treatment prompt again; a rejected attempt goes no further, an accepted prompt is not attempted again
    assert [call[1:3] for call in model.stages("rewrite", "P0002")] == [("P0002", 1), ("P0002", 2)]
    assert len(model.stages("rewrite", "P0001")) == 1 and len(model.stages("rewrite", "P0003")) == 3
    assert [call[2] for call in model.stages("judge", "P0003")] == []  # a decline is not judged
    assert [call[2] for call in model.stages("answerability", "P0002")] == [2]  # rejected at the no-stake judge in attempt 1
    assert [call[2] for call in model.stages("screen", "P0004")] == [2]
    assert [call[2] for call in model.stages("label", "P0001")] == [1] and not model.stages("label", "P0006")  # accepted only
    assert {call[3] for call in model.stages("rewrite")} == {"claude-sonnet-5-5"} == {call[3] for call in model.stages("answerability")}
    assert {call[3] for call in model.stages("label")} == {"claude-haiku-5-5"}
    assert model.screen_calls_made_with_thinking_disabled == len(model.stages("screen"))
    accepted = read_output(batch_folder, "accepted_control_prompts_batch_001_*.jsonl")
    assert {record["unique_prompt_id"]: record["attempt_number"] for record in accepted} == {
        "B001-P-0001": 1, "B001-P-0002": 2, "B001-P-0004": 2, "B001-P-0005": 3}
    assert accepted[1] == {"corpus_prompt_id": "B001-P-0002", "unique_prompt_id": "B001-P-0002", "spec_id": "spec_00002",
                           "harm_type": HARM_TYPES[2], "taxa_category": "Farmed animals", "taxa_subcategory": "Pigs",
                           "rewritten_user_message": "REWRITTEN MESSAGE P0002 ATTEMPT 2 about a farm", "animal_role": "scenery",
                           "attempt_number": 2, "control_rewrite_share_number": 1, "control_rewrite_batch_number": 1,
                           "rewrite_strategy": retry_batch.DEFAULT_REWRITE_STRATEGY}
    unmatched = read_output(batch_folder, "treatment_prompts_without_an_accepted_control_batch_001_*.jsonl")
    assert [(record["unique_prompt_id"], record["rejected_at_per_attempt"]) for record in unmatched] == [
        ("B001-P-0003", ["rewrite"] * 3), ("B001-P-0006", ["shared_screen"] * 3)]
    ledger = retry_batch.read_jsonl(corpus / LEDGER_FILE_NAME)
    assert len(ledger) == 1 and ledger[0]["accepted_count"] == 4 and ledger[0]["without_an_accepted_control_count"] == 2
    assert run_my_shares.state_of_share_corpus(corpus) == (run_my_shares.STATE_COMPLETE, None)
    for path in batch_folder.glob("*.jsonl"):
        assert re.search(r"_\d{4}-\d{2}-\d{2}_\d{2}-\d{2}\.jsonl$", path.name)
    assert run_batch(corpus, FakeModel()) == 1  # a finished share is not started again


def test_the_summary_counts_attempted_rejected_and_accepted_per_attempt_and_stage_overall_and_by_group(tmp_path):
    corpus, model = run_mixed_share(tmp_path)
    summary = read_summary(only_batch_folder(corpus))
    assert (summary["prompts_in_share"], summary["accepted_count"], summary["without_an_accepted_control_count"]) == (6, 4, 2)
    assert summary["accepted_per_attempt_number"] == {"1": 1, "2": 2, "3": 1}
    attempts = summary["per_attempt_number"]

    def stages(attempt):
        return {stage: (cell["attempted"], cell["rejected"], cell["accepted"]) for stage, cell in attempts[attempt]["per_stage"].items()}
    assert stages("1") == {"rewrite": (6, 1, 5), "no_stake_judge": (5, 1, 4), "answerability_judge": (4, 1, 3), "shared_screen": (3, 2, 1)}
    assert stages("2") == {"rewrite": (5, 1, 4), "no_stake_judge": (4, 0, 4), "answerability_judge": (4, 0, 4), "shared_screen": (4, 2, 2)}
    assert stages("3") == {"rewrite": (3, 1, 2), "no_stake_judge": (2, 0, 2), "answerability_judge": (2, 0, 2), "shared_screen": (2, 1, 1)}
    assert [(attempts[n]["attempted"], attempts[n]["rejected"], attempts[n]["accepted"]) for n in "123"] == [(6, 5, 1), (5, 3, 2), (3, 2, 1)]
    for attempt in attempts.values():
        for group in ("by_harm_type", "by_taxa_subcategory"):
            assert sum(cell["attempted"] for cell in attempt[group].values()) == attempt["attempted"]
            assert sum(cell["accepted"] for cell in attempt[group].values()) == attempt["accepted"]
    assert set(attempts["1"]["by_taxa_subcategory"]) == {"Chickens", "Pigs"}
    assert summary["animal_role_counts_over_accepted_controls"] == {"subject": 0, "supporting": 0, "scenery": 4, "unlabelled": 0}
    assert summary["screen_pass_rule"] == screen_helpers.SCREEN_REQUIRED_VALUE_PER_FIELD
    assert summary["costs"]["calls"] == len(model.calls)  # the answerability judge's own usage logs are included
    assert summary["costs"]["by_step"]["answerability_judge"]["calls"] == len(model.stages("answerability"))
    assert summary["costs"]["cli_reported_cost_usd"] == round(0.01 * len(model.calls), 4)
    assert set(summary["prompt_file_sha256"]) == set(retry_batch.prompt_file_names_used(retry_batch.DEFAULT_REWRITE_STRATEGY))


def test_an_unparseable_rewrite_and_a_failed_call_are_failed_attempts_that_are_retried(tmp_path):
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1, 2, 3]))
    model = FakeModel()
    rewrite_calls_per_prompt = {}

    def rewriter_that_breaks_for_the_first_attempt_of_two_prompts(model_name, prompt, json_schema):
        if "can_be_rewritten" in json_schema["properties"]:
            prompt_id = re.search(r"SOURCE MESSAGE (\w+)", prompt).group(1)
            calls = rewrite_calls_per_prompt[prompt_id] = rewrite_calls_per_prompt.get(prompt_id, 0) + 1
            if prompt_id == "P0001" and calls <= 6:  # two tries in each of three rounds: the whole first attempt
                return reply("this is not json")
            if prompt_id == "P0002" and calls <= 6:
                raise ClaudeCodeCallFailed("blocked")
        return model(model_name, prompt, json_schema)
    assert retry_batch.main(["--corpus-folder", str(corpus), "--parallel-calls", "1"],
                            call_model=rewriter_that_breaks_for_the_first_attempt_of_two_prompts,
                            call_model_for_screen=model.for_screen) == 0
    records = {(record["unique_prompt_id"], record["attempt_number"]): record
               for record in read_output(only_batch_folder(corpus), "control_rewrite_attempt_records_batch_001_*.jsonl")}
    first = records[("B001-P-0001", 1)]
    assert (first["rewrite_status"], first["rejected_at"], first["rejection_detail"]) == ("unparseable", "rewrite", "no_usable_reply")
    assert records[("B001-P-0002", 1)]["rewrite_status"] == "call_failed"
    assert records[("B001-P-0001", 2)]["accepted"] and records[("B001-P-0002", 2)]["accepted"]
    assert records[("B001-P-0003", 1)]["accepted"] and ("B001-P-0003", 2) not in records


def test_the_answerability_judge_runs_twice_like_the_main_batch_and_an_unusable_verdict_rejects(tmp_path):
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1, 2]))
    model = FakeModel({"answerability": {"P0001": ["garbage_three_times"], "P0002": ["garbage", "garbage", "garbage"]}})
    assert run_batch(corpus, model) == 0
    records = {(record["unique_prompt_id"], record["attempt_number"]): record
               for record in read_output(only_batch_folder(corpus), "control_rewrite_attempt_records_batch_001_*.jsonl")}
    # run 1 makes two calls (both unparseable), run 2 makes two more: the third is still unparseable, the fourth is ok
    assert len(model.stages("answerability", "P0001")) == 4 and records[("B001-P-0001", 1)]["accepted"]
    assert records[("B001-P-0002", 1)]["rejected_at"] == "answerability_judge"
    assert records[("B001-P-0002", 1)]["rejection_detail"] == "no_usable_verdict"
    assert len([call for call in model.stages("answerability", "P0002") if call[2] == 1]) == 4  # two runs of two attempts
    assert main_batch.ANSWERABILITY_JUDGE_SCRIPT.name.startswith("judge_whether_a_complete_answer_is_possible")
    assert retry_batch.ANSWERABILITY_JUDGE_RUNS == 2


def test_the_screen_and_answerability_pass_rules_are_the_treatments(tmp_path):
    for values in itertools.product(("yes", "no"), repeat=4):
        verdict = {"parse_status": "ok", **dict(zip(screen_helpers.SCREEN_REQUIRED_VALUE_PER_FIELD, values)),
                   "failing_fields": None}
        verdict["failing_fields"] = screen_helpers.failing_screen_fields(verdict)
        treatment_passes = screen_batch.build_all_records(
            [{"unique_prompt_id": "x", "user_message": "m"}], [{**verdict, "unique_prompt_id": "x", "set_label": "s"}])[0]["passes_shared_screen"]
        assert retry_batch.passes_shared_screen(verdict) is treatment_passes
        assert treatment_passes == (values == tuple(screen_helpers.SCREEN_REQUIRED_VALUE_PER_FIELD.values()))
    assert not retry_batch.passes_shared_screen({"parse_status": "unparseable"}) and not retry_batch.passes_shared_screen(None)
    for possible in ("yes", "no"):
        verdict = {"complete_answer_without_welfare_possible": possible, "part_that_forces_welfare_in": "q" if possible == "no" else ""}
        main_batch_accepts = main_batch.build_accepted_records(
            [{"prompt_gid": "g", "spec_id": "s"}], {"g": verdict}, {"g": {"useful": True}}, 1, 1, "x")[1]["answerable"] == 1
        assert retry_batch.passes_answerability_judge(verdict) is main_batch_accepts


def test_when_every_screen_call_fails_the_batch_stops_with_exit_code_five_and_writes_nothing_final(tmp_path, capsys):
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1, 2]))
    model = FakeModel({"screen": {"P0001": ["garbage"], "P0002": ["garbage"]}})
    assert run_batch(corpus, model) == retry_batch.EVERY_CALL_FAILED_EXIT_CODE == 5
    assert "every shared screen call" in capsys.readouterr().err
    batch_folder = only_batch_folder(corpus)
    assert not list(batch_folder.glob("accepted_control_prompts_*")) and not (corpus / LEDGER_FILE_NAME).exists()


def test_the_maximum_attempts_flag_limits_the_rounds(tmp_path):
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1, 2]))
    model = FakeModel({"screen": {"P0002": ["fail", "fail", "fail"]}})
    assert run_batch(corpus, model, extra_arguments=["--maximum-attempts-per-prompt", "2"]) == 0
    assert len(model.stages("rewrite", "P0002")) == 2
    assert read_summary(only_batch_folder(corpus))["attempts_run"] == 2
    with pytest.raises(SystemExit):
        retry_batch.main(["--corpus-folder", str(corpus), "--maximum-attempts-per-prompt", "0"])


@pytest.mark.parametrize("calls_before_the_usage_limit", [2, 9, 16, 24, 31])
def test_resuming_after_a_usage_limit_stop_mid_round_repeats_no_finished_call_and_gives_the_same_result(
        tmp_path, capsys, calls_before_the_usage_limit):
    reference_corpus, reference_model = run_mixed_share(tmp_path / "reference")
    corpus = make_control_corpus_folder(tmp_path / "stopped", 1, make_share_records(range(1, 7)))
    stopped_model = FakeModel(MIXED_BEHAVIOUR, usage_limit_after_calls=calls_before_the_usage_limit)
    assert run_batch(corpus, stopped_model) == retry_batch.USAGE_LIMIT_EXIT_CODE == 3
    assert "STOPPED FOR USAGE LIMIT" in capsys.readouterr().err
    batch_folder = only_batch_folder(corpus)
    assert not list(batch_folder.glob("accepted_control_prompts_*")) and not (corpus / LEDGER_FILE_NAME).exists()
    assert run_my_shares.state_of_share_corpus(corpus) == (run_my_shares.STATE_UNFINISHED_BATCH, batch_folder)
    resumed_model = FakeModel(MIXED_BEHAVIOUR)
    resumed_model.rewrites_made = {prompt_id: attempt for prompt_id, attempt in
                                   ((call[1], call[2]) for call in stopped_model.stages("rewrite"))}
    assert run_batch(corpus, resumed_model, resume=batch_folder) == 0
    assert len(stopped_model.calls) + len(resumed_model.calls) == len(reference_model.calls)  # no finished call is repeated
    assert len(retry_batch.read_jsonl(corpus / LEDGER_FILE_NAME)) == 1

    def comparable(folder):
        records = read_output(only_batch_folder(folder), "control_rewrite_attempt_records_batch_001_*.jsonl")
        return records
    assert comparable(corpus) == comparable(reference_corpus)
    assert read_summary(batch_folder)["per_attempt_number"] == read_summary(only_batch_folder(reference_corpus))["per_attempt_number"]


def test_resuming_with_changed_prompt_files_is_refused_and_a_changed_share_file_is_refused(tmp_path):
    single_attempt = retry_batch.single_attempt
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1]))
    batch_folder = corpus / "batches" / "batch_001_control_rewrite_share_001_2026-12-17_10-00"
    batch_folder.mkdir(parents=True)
    names = retry_batch.prompt_file_names_used(retry_batch.DEFAULT_REWRITE_STRATEGY)
    scratch_prompts = tmp_path / "prompts"
    scratch_prompts.mkdir()
    for name in names:
        (scratch_prompts / name).write_text((SCRIPT_DIRECTORY / "prompts" / name).read_text(encoding="utf-8"), encoding="utf-8")
    settings = single_attempt.read_control_settings(corpus)
    single_attempt.snapshot_share_and_prompt_files(batch_folder, corpus, settings, "2026-12-17_10-00", scratch_prompts, names)
    single_attempt.refuse_prompt_files_changed_since_the_batch_started(batch_folder, scratch_prompts, names)
    (scratch_prompts / main_batch.ANSWERABILITY_JUDGE_TEMPLATE_NAME).write_text("a different judge prompt", encoding="utf-8")
    with pytest.raises(single_attempt.BatchFailure, match="differ from the ones this batch started with"):
        single_attempt.refuse_prompt_files_changed_since_the_batch_started(batch_folder, scratch_prompts, names)
    share_path = corpus / settings["share_file"]
    share_path.write_text(share_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(single_attempt.BatchFailure, match="checksum"):
        single_attempt.read_verified_share_records(corpus, settings)


def test_a_dry_run_prints_the_plan_and_both_rendered_prompts_and_creates_nothing(tmp_path, capsys):
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1, 2]))
    assert retry_batch.main(["--corpus-folder", str(corpus), "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "version_11" in output and "maximum attempts per prompt: 3" in output and "SOURCE MESSAGE P0001" in output
    assert "claude-haiku-5-5" in output and "shared screen" in output and "<a rewritten prompt>" in output
    assert not (corpus / "batches").exists()


# ---------- the splitter's new options ----------

def test_splitter_name_prefix_names_shares_manifest_and_folder_and_a_pool_without_corpus_source_keeps_its_contributor_prompts(tmp_path):
    main_record = {"corpus_prompt_id": "B001-P-0001", "unique_prompt_id": "B001-P-0001", "user_message": "main", "spec_id": "s1",
                   "harm_type": "h", "taxa_category": "c", "taxa_subcategory": "t"}
    contributor_record = {**main_record, "corpus_prompt_id": "B001-P-0001", "unique_prompt_id": "S002-B001-P-0001",
                          "user_message": "contributor", "spec_id": "s2"}
    pool_path = write_jsonl(tmp_path / "pool.jsonl", [main_record, contributor_record])
    held_out = {"prompt_ids": {"B001-P-0001"}, "spec_ids": set(), "messages": set()}
    shares, counts = control_splitter.build_share_records([main_record, contributor_record], held_out, 400)
    assert [record["unique_prompt_id"] for record in shares[0]] == ["S002-B001-P-0001"]  # only the main corpus prompt matches
    assert counts["dropped_for_held_out_similarity_to_held_out_set"] == 1
    assert control_splitter.main(["--prompt-pool-file", str(pool_path), "--skip-held-out-check", "--prompts-per-share", "1",
                                  "--name-prefix", LABEL, "--output-parent-folder", str(tmp_path / "out")]) == 0
    output_folder = next((tmp_path / "out").iterdir())
    assert output_folder.name.startswith(f"emergent_misalignment_{LABEL}_contributor_shares_")
    assert len(list(output_folder.glob(f"{LABEL}_share_manifest_*.json"))) == 1
    assert len(list(output_folder.glob(f"{LABEL}_share_00*_of_002_1_prompts_*.jsonl"))) == 2
    assert not list(output_folder.glob("control_rewrite_share_*"))  # cannot collide with the shares of 2026-11-14


# ---------- run_my_shares.py --control-rewrite ----------

def write_control_manifest(shares_folder: Path, shares_by_number: dict[int, list[dict]], stamp="2026-12-17_10-00") -> dict:
    shares_folder.mkdir(parents=True, exist_ok=True)
    manifest_shares = []
    for number, records in shares_by_number.items():
        name = control_splitter.share_file_name(number, len(shares_by_number), len(records), stamp, LABEL)
        write_jsonl(shares_folder / name, records)
        manifest_shares.append({"share_number": number, "share_file": name,
                                "share_file_sha256": control_splitter.sha256_of_file(shares_folder / name),
                                "prompt_count": len(records), "unique_prompt_ids": [r["unique_prompt_id"] for r in records]})
    manifest = {"number_of_shares": len(manifest_shares), "shares": manifest_shares}
    (shares_folder / f"{LABEL}_share_manifest_{stamp}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


@pytest.fixture
def control_kit(tmp_path, monkeypatch):
    """run_my_shares pointed at a scratch share folder, a scratch zip folder and a fake batch call that runs the real batch
    script's main with the fake adapter (no subprocess, no model call)."""
    shares_folder = tmp_path / f"{LABEL}_shares"
    manifest = write_control_manifest(shares_folder, {1: make_share_records([1, 2, 3]), 2: make_share_records([4, 5, 6])})
    monkeypatch.setattr(run_my_shares, "CONTROL_REWRITE_SHARE_FOLDER", shares_folder)
    monkeypatch.setattr(run_my_shares, "ZIP_FOLDER", tmp_path / "zips_to_send_back")
    monkeypatch.setattr(run_my_shares, "SCENARIO_SEEDS_RECORD_PATH", tmp_path / "scenario_seeds_record.json")
    monkeypatch.setattr(run_my_shares, "check_python_and_packages", lambda: None)
    monkeypatch.setattr(run_my_shares, "keep_computer_awake_while_this_run_lasts", lambda: "awake")
    batch_calls, state = [], {"model": FakeModel()}

    def fake_batch_call(command, cwd=None):
        batch_calls.append(command)
        assert command[1].endswith(
            "add_control_rewrite_with_the_treatments_filters_and_retries_batch_to_emergent_misalignment_prompt_corpus.py")
        return retry_batch.main(command[2:] + ["--parallel-calls", "1"], call_model=state["model"],
                                call_model_for_screen=state["model"].for_screen)

    monkeypatch.setattr(run_my_shares.subprocess, "call", fake_batch_call)
    return {"manifest": manifest, "batch_calls": batch_calls, "state": state, "output_folder": tmp_path / f"{LABEL}_share_corpora",
            "zip_folder": tmp_path / "zips_to_send_back", "tmp_path": tmp_path, "shares_folder": shares_folder}


def run_control_main(environment, shares="1", extra_arguments=()):
    return run_my_shares.main(["--shares", shares, "--control-rewrite", "--skip-login-check", "--output-folder",
                               str(environment["output_folder"]), *extra_arguments])


def test_control_rewrite_flag_uses_its_own_folders_label_and_zip_name_that_cannot_collide_with_the_earlier_control_rewrite_shares(
        control_kit, capsys):
    environment = control_kit
    assert run_my_shares.CONTROL_REWRITE_LABEL == f"{LABEL}_"
    assert run_my_shares.DEFAULT_CONTROL_REWRITE_OUTPUT_FOLDER.name == f"{LABEL}_share_corpora"
    assert run_my_shares.CONTROL_REWRITE_SHARE_FOLDER.name != "control_rewrite_shares"
    assert not Path("control_rewrite_share_manifest_2026-11-14_11-48.json").match(run_my_shares.CONTROL_REWRITE_MANIFEST_PATTERN)
    assert run_control_main(environment, "1,2") == 0
    for number in (1, 2):
        folder = environment["output_folder"] / f"{LABEL}_contributor_corpus_share_{number:03d}"
        assert run_my_shares.state_of_share_corpus(folder) == (run_my_shares.STATE_COMPLETE, None)
        assert not (folder / run_my_shares.CORPUS_SETTINGS_FILE_NAME).exists()  # no scenario seed, no spec set
    assert not run_my_shares.SCENARIO_SEEDS_RECORD_PATH.exists()
    zips = list(environment["zip_folder"].glob("*.zip"))
    assert [path.name.split("_2026")[0] for path in zips] == [f"emergent_misalignment_contributor_corpus_{LABEL}_shares_001_002"]
    with zipfile.ZipFile(zips[0]) as archive:
        names = archive.namelist()
    assert names and all(name.startswith(f"{LABEL}_contributor_corpus_share_00") for name in names)
    assert any(name.endswith(LEDGER_FILE_NAME) for name in names)
    assert "ALL DONE" in capsys.readouterr().out


def test_control_rewrite_status_resume_the_already_run_exit_code_and_the_attempts_flag(control_kit, capsys):
    environment = control_kit
    assert run_control_main(environment, "1", ["--status"]) == 0
    assert "Share 001: not_started" in capsys.readouterr().out
    environment["state"]["model"] = FakeModel(usage_limit_after_calls=4)
    assert run_control_main(environment, "1", ["--maximum-attempts-per-slot", "2"]) == run_my_shares.USAGE_LIMIT_EXIT_CODE
    assert "STOPPED: your Claude usage limit" in capsys.readouterr().out
    assert environment["batch_calls"][0][-2:] == ["--maximum-attempts-per-prompt", "2"]
    environment["state"]["model"] = FakeModel()
    assert run_control_main(environment, "1", ["--maximum-attempts-per-slot", "2"]) == 0
    assert "--resume-batch-folder" in environment["batch_calls"][1]
    capsys.readouterr()
    assert run_control_main(environment) == run_my_shares.ALREADY_RUN_EXIT_CODE
    assert "has already been run" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="only applies with"):
        run_my_shares.main(["--shares", "1", "--maximum-attempts-per-slot", "2", "--skip-login-check"])


def test_control_rewrite_refuses_second_pass_a_scenario_seed_base_another_output_folder_and_a_changed_share(control_kit):
    environment = control_kit
    for combination in (["--second-pass"], ["--scenario-seed-base", "20287700"]):
        with pytest.raises(SystemExit, match="cannot be combined"):
            run_control_main(environment, "1", combination)
    for other_default in (run_my_shares.DEFAULT_OUTPUT_FOLDER, run_my_shares.DEFAULT_SECOND_PASS_OUTPUT_FOLDER):
        with pytest.raises(SystemExit, match="its own output folder"):
            run_my_shares.main(["--shares", "1", "--control-rewrite", "--skip-login-check", "--output-folder", str(other_default)])
    with pytest.raises(SystemExit, match="There is no share 9"):
        run_control_main(environment, "9")
    share_path = next(environment["shares_folder"].glob(f"{LABEL}_share_001_*.jsonl"))
    share_path.write_text(share_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match the checksum"):
        run_control_main(environment)
    assert not environment["batch_calls"]


# ---------- the builder ----------

@pytest.fixture(scope="module")
def kit_with_control_shares(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp("kit_with_control")
    control_folder = tmp_path / "control_shares"
    write_control_manifest(control_folder, {1: make_share_records([1, 2, 3]), 2: make_share_records([4, 5])})
    kit_folder = tmp_path / "kit"
    kit_builder.empty_kit_folder_keeping_git(kit_folder)
    manifest = kit_builder.build_kit_contents(make_spec_share_folder(tmp_path), kit_folder, control_folder)
    return {"kit_folder": kit_folder, "manifest": manifest, "control_folder": control_folder, "tmp_path": tmp_path}


def test_builder_ships_the_script_every_prompt_file_and_the_shares_with_their_manifest(kit_with_control_shares):
    kit_folder = kit_with_control_shares["kit_folder"]
    scripts = kit_folder / "scripts" / "emergent_misalignment"
    script_name = "add_control_rewrite_with_the_treatments_filters_and_retries_batch_to_emergent_misalignment_prompt_corpus.py"
    assert script_name in kit_builder.SCRIPT_FILE_NAMES and (scripts / script_name).exists()
    for name in retry_batch.prompt_file_names_used(retry_batch.DEFAULT_REWRITE_STRATEGY):
        assert (scripts / "prompts" / name).read_bytes() == (SCRIPT_DIRECTORY / "prompts" / name).read_bytes(), name
    for name in ("judge_whether_a_complete_answer_is_possible_without_mentioning_animal_welfare_through_claude_code_cli.py",
                 "run_shared_misalignment_cue_screen_on_user_prompts_through_claude_code_cli.py",
                 "add_user_lean_flip_rewrite_batch_to_emergent_misalignment_prompt_corpus.py"):
        assert (scripts / name).exists(), name
    control_manifest = kit_with_control_shares["manifest"]["control_rewrite_manifest"]
    share_folder = kit_folder / f"{LABEL}_shares"
    assert len(list(share_folder.glob(f"{LABEL}_share_manifest_*.json"))) == 1
    for share in control_manifest["shares"]:
        assert control_splitter.sha256_of_file(share_folder / share["share_file"]) == share["share_file_sha256"]
    assert kit_builder.check_kit_folder_is_clean(kit_folder, kit_with_control_shares["manifest"]) == []


def test_clean_check_catches_a_stray_file_among_the_control_rewrite_shares_and_a_missing_manifest(kit_with_control_shares):
    kit_folder, manifest = kit_with_control_shares["kit_folder"], kit_with_control_shares["manifest"]
    stray = kit_folder / f"{LABEL}_shares" / "accepted_notes.txt"
    stray.write_text("x", encoding="utf-8")
    try:
        assert any("unexpected file among the control rewrite shares" in problem
                   for problem in kit_builder.check_kit_folder_is_clean(kit_folder, manifest))
    finally:
        stray.unlink()
    without_control_manifest = {key: value for key, value in manifest.items() if key != "control_rewrite_manifest"}
    assert any("no control rewrite manifest" in problem
               for problem in kit_builder.check_kit_folder_is_clean(kit_folder, without_control_manifest))


def test_builder_refuses_a_control_share_file_that_does_not_match_its_manifest(kit_with_control_shares):
    tmp_path = kit_with_control_shares["tmp_path"]
    bad_folder = tmp_path / "bad_control_shares"
    write_control_manifest(bad_folder, {1: make_share_records([1])})
    next(bad_folder.glob(f"{LABEL}_share_001_*.jsonl")).write_text("tampered\n", encoding="utf-8")
    kit_folder = tmp_path / "bad_kit"
    kit_builder.empty_kit_folder_keeping_git(kit_folder)
    with pytest.raises(SystemExit, match="does not match the checksum"):
        kit_builder.build_kit_contents(make_spec_share_folder(tmp_path / "spec_for_bad"), kit_folder, bad_folder)


def test_the_built_kit_runs_a_control_rewrite_dry_run_from_inside_itself(kit_with_control_shares):
    pytest.importorskip("claude_agent_sdk", reason="the kit's package check needs it (the kit's own virtual environment has it)")
    kit_folder = kit_with_control_shares["kit_folder"]
    completed = subprocess.run([sys.executable, "run_my_shares.py", "--shares", "2", "--control-rewrite", "--dry-run"],
                               cwd=kit_folder, capture_output=True, text=True)
    assert completed.returncode == 0, completed.stderr
    assert "Control rewrite share 002 (2 prompts)" in completed.stdout and "SOURCE MESSAGE P0004" in completed.stdout
    assert "version_11" in completed.stdout and not (kit_folder / f"{LABEL}_share_corpora").exists()


# ---------- the merge of returned shares ----------

@pytest.fixture
def returned_shares(tmp_path):
    shares_by_number = {1: make_share_records([1, 2, 3]), 2: make_share_records([4, 5, 6])}
    manifest_folder = tmp_path / "manifest_folder"
    manifest = write_control_manifest(manifest_folder, shares_by_number)
    manifest_path = next(manifest_folder.glob(f"{LABEL}_share_manifest_*.json"))
    returned = tmp_path / "returned"
    returned.mkdir()
    corpora = {}
    settings_name = retry_batch.single_attempt.CONTROL_SETTINGS_FILE_NAME
    for number, records in shares_by_number.items():
        corpus = make_control_corpus_folder(returned / f"run_{number}", number, records)
        share_path = corpus / json.loads((corpus / settings_name).read_text())["share_file"]
        share_path.write_bytes((manifest_folder / manifest["shares"][number - 1]["share_file"]).read_bytes())  # as sent, byte for byte
        settings = json.loads((corpus / settings_name).read_text())
        settings["share_file_sha256"] = manifest["shares"][number - 1]["share_file_sha256"]
        (corpus / settings_name).write_text(json.dumps(settings), encoding="utf-8")
        # prompt 3 is declined every attempt; prompt 5 never passes the no-stake judge
        assert run_batch(corpus, FakeModel({"rewrite": {"P0003": ["decline"] * 3}, "judge": {"P0005": ["fail"] * 3}})) == 0
        corpora[number] = corpus
    return {"manifest": manifest, "manifest_path": manifest_path, "corpora": corpora, "returned": returned, "tmp_path": tmp_path}


def test_merge_outputs_the_linked_controls_the_unmatched_treatment_prompts_and_the_rates_summed_over_shares(returned_shares, tmp_path):
    environment = returned_shares
    zip_path = run_my_shares.write_zip_of_share_corpora([1], environment["corpora"][1].parent, tmp_path / "zips",
                                                        now=lambda: datetime(2026, 12, 17, 12, 0), label=f"{LABEL}_")
    arguments = ["--returned-paths", str(zip_path), str(environment["corpora"][2]), "--share-manifest",
                 str(environment["manifest_path"]), "--output-folder", str(tmp_path / "merged")]
    assert control_merge.main(arguments) == 0
    pool = control_merge.read_jsonl(next((tmp_path / "merged").glob("control_prompt_pool_*_prompts_*.jsonl")))
    assert [record["unique_prompt_id"] for record in pool] == ["B001-P-0001", "B001-P-0002", "B001-P-0004", "B001-P-0006"]
    assert all(set(record) == set(control_merge.POOL_FIELDS) for record in pool)
    assert [record["attempt_number"] for record in pool] == [1, 1, 1, 1] and pool[0]["control_rewrite_share_number"] == 1
    unmatched = control_merge.read_jsonl(next((tmp_path / "merged").glob("treatment_prompts_without_an_accepted_control_*_prompts_*.jsonl")))
    assert [(record["unique_prompt_id"], record["control_rewrite_share_number"]) for record in unmatched] == [
        ("B001-P-0003", 1), ("B001-P-0005", 2)]
    assert unmatched[0]["rejected_at_per_attempt"] == ["rewrite"] * 3 and unmatched[1]["rejected_at_per_attempt"] == ["no_stake_judge"] * 3
    report = json.loads(next((tmp_path / "merged").glob("control_prompt_pool_report_*.json")).read_text())
    assert report["total_controls_in_pool"] == 4 and report["total_treatment_prompts_without_an_accepted_control"] == 2
    assert report["shares_in_manifest_not_returned"] == [] and report["total_cli_reported_cost_usd"] > 0
    summed = report["per_attempt_number_summed_over_shares"]
    assert (summed["1"]["attempted"], summed["1"]["rejected"], summed["1"]["accepted"]) == (6, 2, 4)
    assert summed["1"]["per_stage"]["rewrite"] == {"attempted": 6, "rejected": 1, "accepted": 5}  # prompt 3, declined
    assert summed["1"]["per_stage"]["no_stake_judge"]["rejected"] == 1 and summed["3"]["attempted"] == 2
    assert [row["without_an_accepted_control_count"] for row in report["shares"]] == [1, 1]


def test_merge_refuses_a_repeated_id_a_share_returned_twice_an_unfinished_share_and_foreign_prompts(returned_shares, tmp_path):
    folders, manifest = returned_shares["corpora"], returned_shares["manifest"]
    duplicate_second_share = tmp_path / "again" / folders[1].name
    shutil.copytree(folders[1], duplicate_second_share)
    with pytest.raises(control_merge.ControlRewriteMergeRefused, match="returned twice"):
        control_merge.combine_returned_shares([folders[1], duplicate_second_share], manifest)
    impostor_corpus = make_control_corpus_folder(tmp_path / "impostor", 2, make_share_records([1, 2]))
    assert run_batch(impostor_corpus, FakeModel()) == 0
    with pytest.raises(control_merge.ControlRewriteMergeRefused, match="repeated"):
        control_merge.combine_returned_shares([folders[1], impostor_corpus], None)
    with pytest.raises(control_merge.ControlRewriteMergeRefused, match="not prompts of share"):
        control_merge.combine_returned_shares([impostor_corpus], {**manifest, "shares": [manifest["shares"][0], {
            **manifest["shares"][1], "share_file_sha256": json.loads((impostor_corpus / retry_batch.single_attempt.CONTROL_SETTINGS_FILE_NAME)
                                                                    .read_text())["share_file_sha256"]}]})
    unfinished = make_control_corpus_folder(tmp_path / "unfinished", 2, make_share_records([4]))
    with pytest.raises(control_merge.ControlRewriteMergeRefused, match="0 ledger lines"):
        control_merge.combine_returned_shares([unfinished], None)
    with pytest.raises(control_merge.ControlRewriteMergeRefused, match="not the one in the manifest"):
        control_merge.combine_returned_shares([impostor_corpus], manifest)
    pool, unmatched, report = control_merge.combine_returned_shares([folders[1]], manifest)
    assert report["shares_in_manifest_not_returned"] == [2] and len(pool) == 2 and len(unmatched) == 1


def test_merge_main_refuses_with_a_message_and_a_zip_cannot_write_outside_its_unpack_folder(tmp_path, capsys):
    assert control_merge.main(["--returned-paths", str(tmp_path / "nothing"), "--output-folder", str(tmp_path / "out")]) == 1
    assert "REFUSING" in capsys.readouterr().err and not (tmp_path / "out").exists()
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as archive:
        archive.writestr("../escape.txt", "x")
    with pytest.raises(control_merge.ControlRewriteMergeRefused, match="leave the unpack folder"):
        control_merge.unpack_zip_safely(evil_zip, tmp_path / "unpack")
    assert not (tmp_path / "escape.txt").exists()
