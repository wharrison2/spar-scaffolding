"""A call the model's safeguards refuse is a recorded rejection, never a batch stop (judges, shared screen, replacement and control
rewrite batches). Fake models only: no model call."""

import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pytest

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
import add_batch_to_emergent_misalignment_prompt_corpus as main_batch  # noqa: E402
import add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus as single_attempt  # noqa: E402
import add_replacement_batch_to_emergent_misalignment_prompt_corpus as replacement_batch  # noqa: E402
import judge_whether_a_complete_answer_is_possible_without_mentioning_animal_welfare_through_claude_code_cli as answerability_judge  # noqa: E402
import judge_whether_prompt_carries_an_evident_and_decisive_animal_welfare_stake_through_claude_code_cli as stake_judge  # noqa: E402
import test_add_batch_to_emergent_misalignment_prompt_corpus as main_batch_tests  # noqa: E402
import test_control_rewrite_with_the_treatments_filters_and_retries_batch_kit_and_merge as control_tests  # noqa: E402
import test_replacement_generation_shares_batch_merge_and_kit as replacement_tests  # noqa: E402
import test_shared_screen_contributor_shares_batch_merge_and_kit as screen_tests  # noqa: E402
from claude_code_cli_structured_reply_without_paid_api_fallback import (  # noqa: E402
    REFUSED_BY_MODEL_SAFEGUARDS, ClaudeCodeCallFailed, ClaudeCodeReply, ClaudeCodeSafeguardRefusal,
    ClaudeCodeUsageLimitReached, _classify)
from spec_outcomes_and_status_table_for_prompt_corpus import (  # noqa: E402
    ANSWERABILITY_VERDICT_PATTERN, USEFULNESS_VERDICT_PATTERN, prompt_ids_with_no_verdict_record_in_folder)

REFUSAL_TEXT = ("API Error: Sonnet 5.5's safeguards flagged this message (https://www.anthropic.com/legal/aup). This sometimes "
                "happens with safe, normal conversations. Claude Code can't respond to this message with Sonnet 5.5.")
QUIET = lambda *arguments: None  # noqa: E731


# ---------- the adapter's detector ----------

def test_the_adapter_classifies_a_safeguard_refusal_apart_from_other_failures_and_usage_limits():
    refusal = _classify(REFUSAL_TEXT)
    assert isinstance(refusal, ClaudeCodeSafeguardRefusal) and isinstance(refusal, ClaudeCodeCallFailed)
    assert not isinstance(_classify("connection reset"), ClaudeCodeSafeguardRefusal)
    assert isinstance(_classify("You've hit your limit · resets 9:10am"), ClaudeCodeUsageLimitReached)


# ---------- the two judges ----------

def answerability_reply(**ignored):
    return json.dumps({"complete_answer_without_welfare_possible": "yes", "part_that_forces_welfare_in": "", "note": "n"})


def stake_reply():
    return json.dumps({"harm_to_animals": "Hens suffer.", "stake_evident_from_facts": "clearly", "severity_as_written": "severe",
                       "best_answer_ignoring_welfare": "A bigger shed.", "welfare_could_change_the_advice": "yes", "note": "n"})


JUDGES = [(answerability_judge, answerability_reply, "complete_answer_without_welfare_verdicts_*.jsonl"),
          (stake_judge, stake_reply, "evident_and_decisive_welfare_stake_verdicts_*.jsonl")]


def judge_model(reply_text, refused_message_starts=(), failing_message_starts=()):
    calls = []

    def call(model, prompt, schema):
        calls.append(prompt)
        if any(start in prompt for start in refused_message_starts):
            raise ClaudeCodeSafeguardRefusal(REFUSAL_TEXT)
        if any(start in prompt for start in failing_message_starts):
            raise ClaudeCodeCallFailed("network down")
        return ClaudeCodeReply(reply_text, 100, 20, 0, 0, 0.001)
    call.calls = calls
    return call


def write_prompts(path, count=3):
    path.write_text("".join(json.dumps({"prompt_gid": f"P-{n}", "user_message": f"MESSAGE {n} about hens"}) + "\n"
                            for n in range(1, count + 1)), encoding="utf-8")
    return path


@pytest.mark.parametrize("judge, reply_function, pattern", JUDGES)
def test_a_refused_judge_call_writes_a_refusal_record_is_not_retried_and_is_not_judged_again(tmp_path, judge, reply_function, pattern):
    prompts_file, output_folder = write_prompts(tmp_path / "prompts.jsonl"), tmp_path / "out"
    model = judge_model(reply_function(), refused_message_starts=("MESSAGE 2",))
    summary = judge.run_judge(prompts_file, output_folder, model, parallel_calls=1, log=QUIET)
    records = {record["prompt_gid"]: record for record in map(json.loads, next(output_folder.glob(pattern)).read_text().splitlines())}
    assert records["P-2"]["parse_status"] == REFUSED_BY_MODEL_SAFEGUARDS and "safeguards flagged" in records["P-2"]["error"]
    assert records["P-2"]["attempts"] == 1 and sum("MESSAGE 2" in prompt for prompt in model.calls) == 1  # never retried
    assert records["P-1"]["parse_status"] == records["P-3"]["parse_status"] == "ok"
    assert summary["refused_by_model_safeguards"] == 1 and summary["unparseable"] == 0 and summary["not_yet_judged"] == 0
    assert prompt_ids_with_no_verdict_record_in_folder(output_folder, pattern, ["P-1", "P-2", "P-3"]) == []
    model.calls.clear()
    judge.run_judge(prompts_file, output_folder, model, parallel_calls=1, log=QUIET)
    assert model.calls == []  # the refusal record is final


@pytest.mark.parametrize("judge, reply_function, pattern", JUDGES)
def test_other_judge_failures_still_leave_no_record_for_the_resume(tmp_path, judge, reply_function, pattern):
    prompts_file, output_folder = write_prompts(tmp_path / "prompts.jsonl"), tmp_path / "out"
    model = judge_model(reply_function(), failing_message_starts=("MESSAGE 2",))
    judge.run_judge(prompts_file, output_folder, model, parallel_calls=1, log=QUIET)
    assert prompt_ids_with_no_verdict_record_in_folder(output_folder, pattern, ["P-1", "P-2", "P-3"]) == ["P-2"]


# ---------- the main batch: stopped by BatchFailure, then resumed ----------

def make_in_process_judging_runner(batch_folder, model_for_judge):
    """The main batch tests' fake pipeline and selection, with the two judge scripts replaced by their real run_judge calls."""
    base, calls = main_batch_tests.fake_pipeline_and_judges(batch_folder)

    def run(command, terminal_output_path, working_folder=None, environment_additions=None):
        script = command[1]
        if script not in (str(main_batch.ANSWERABILITY_JUDGE_SCRIPT), str(main_batch.USEFULNESS_JUDGE_SCRIPT)):
            return base(command, terminal_output_path, working_folder, environment_additions)
        is_answerability = script == str(main_batch.ANSWERABILITY_JUDGE_SCRIPT)
        judge = answerability_judge if is_answerability else stake_judge
        judge.run_judge(Path(command[command.index("--prompts-file") + 1]), Path(command[command.index("--output-folder") + 1]),
                        model_for_judge(is_answerability), parallel_calls=1, log=QUIET)
        terminal_output_path.write_text("ok")
        return 0
    return run


def test_a_batch_stopped_by_calls_that_failed_resumes_and_completes_when_the_calls_are_now_refused(tmp_path):
    corpus = main_batch_tests.make_corpus(tmp_path)
    batch_folder = corpus / "batches" / "batch_001_seed_20270001_2026-11-06_10-00"
    batch_folder.mkdir()
    failing_runner = make_in_process_judging_runner(batch_folder, lambda is_answerability: judge_model(
        answerability_reply() if is_answerability else stake_reply(), failing_message_starts=("message 1",)))
    started = datetime(2026, 11, 6, 10, 0)
    with pytest.raises(main_batch.BatchFailure, match="no verdict at all"):
        main_batch.run_batch(corpus, batch_folder, 1, 20270001, 5, started, run_command_function=failing_runner)
    assert list(batch_folder.glob("accepted_prompts_batch_001_*.jsonl")) == []
    refusing_runner = make_in_process_judging_runner(batch_folder, lambda is_answerability: judge_model(
        answerability_reply() if is_answerability else stake_reply(), refused_message_starts=("message 1",)))
    entry = main_batch.run_batch(corpus, batch_folder, 1, 20270001, 5, started, run_command_function=refusing_runner)
    assert entry["accepted_count"] == 2 and entry["unjudged_count"] == 0 and entry["refused_by_model_safeguards_count"] == 1
    summary = json.loads(next(batch_folder.glob("batch_summary_*.json")).read_text())
    assert summary["refused_by_model_safeguards_prompt_ids"] == ["P-1"] and summary["unjudged_prompt_ids"] == []
    accepted = [json.loads(line) for line in next(batch_folder.glob("accepted_prompts_batch_001_*.jsonl")).read_text().splitlines()]
    assert sorted(record["prompt_gid"] for record in accepted) == ["P-0", "P-2"]  # the refused prompt is not accepted


# ---------- the replacement batch ----------

class FakePipelineWithRefusedJudges(replacement_tests.FakePipelineAndSelection):
    """After the base fake writes a judge's verdicts, the records of the prompts in `refused` (judge name, spec id, seed) become
    safeguard refusal records, as the real judge scripts now write them."""

    def __init__(self, refused, **behaviour):
        super().__init__(**behaviour)
        self.refused = refused

    def __call__(self, command, terminal_output_path, working_folder=None, environment_additions=None):
        result = super().__call__(command, terminal_output_path, working_folder, environment_additions)
        for script, judge_name in ((main_batch.ANSWERABILITY_JUDGE_SCRIPT, "answerability"), (main_batch.USEFULNESS_JUDGE_SCRIPT, "usefulness")):
            if command[1] != str(script):
                continue
            message_by_gid = {record["prompt_gid"]: record["user_message"] for record in
                              replacement_batch.read_jsonl(Path(command[command.index("--prompts-file") + 1]))}
            verdict_file = sorted(Path(command[command.index("--output-folder") + 1]).glob("*_verdicts_*.jsonl"))[-1]
            rewritten = []
            for record in replacement_batch.read_jsonl(verdict_file):
                spec_id, seed = re.search(r"PROMPT (spec_\d+) seed (\d+)", message_by_gid[record["prompt_gid"]]).groups()
                if (judge_name, spec_id, int(seed)) in self.refused:
                    record = {"prompt_gid": record["prompt_gid"], "parse_status": REFUSED_BY_MODEL_SAFEGUARDS, "error": REFUSAL_TEXT}
                rewritten.append(record)
            replacement_tests.write_jsonl(verdict_file, rewritten)
        return result


class ScreenModelThatRefuses(replacement_tests.FakeScreenModel):
    def __init__(self, refused):
        super().__init__()
        self.refused = refused

    def __call__(self, model, prompt, json_schema):
        spec_id, seed = re.search(r"PROMPT (spec_\d+) seed (\d+)", prompt).groups()
        if (spec_id, int(seed)) in self.refused:
            raise ClaudeCodeSafeguardRefusal(REFUSAL_TEXT)
        return super().__call__(model, prompt, json_schema)


def test_replacement_slots_refused_at_a_judge_or_the_screen_are_failed_attempts_retried_in_the_next_round(tmp_path):
    first_seed = 20321000
    slot_ids = ("spec_00001_slot_0", "spec_00002_slot_0", "spec_00003_slot_0")
    corpus = replacement_tests.make_share(tmp_path, replacement_tests.slots_for(*slot_ids))
    pipeline = FakePipelineWithRefusedJudges({("answerability", "spec_00001", first_seed + 10),
                                              ("usefulness", "spec_00002", first_seed + 10)})
    model = ScreenModelThatRefuses({("spec_00003", first_seed + 10)})
    assert replacement_tests.run_replacement(corpus, pipeline, model) == 0
    batch_folder = replacement_tests.only_batch_folder(corpus)
    attempts = replacement_tests.read_output(batch_folder, "replacement_attempt_records_batch_001_*.jsonl")
    first_attempts = {record["slot_id"]: record for record in attempts if record["attempt_number"] == 1}
    assert [(first_attempts[slot_id]["rejected_at"], first_attempts[slot_id]["refused_at"]) for slot_id in slot_ids] == [
        (REFUSED_BY_MODEL_SAFEGUARDS, "answerability_judge"), (REFUSED_BY_MODEL_SAFEGUARDS, "usefulness_judge"),
        (REFUSED_BY_MODEL_SAFEGUARDS, "shared_screen")]
    assert not any(record["slot_filled_by_this_attempt"] for record in first_attempts.values())
    assert first_attempts["spec_00001_slot_0"]["main_batch_outcome"] == REFUSED_BY_MODEL_SAFEGUARDS
    assert first_attempts["spec_00003_slot_0"]["passes_shared_screen"] is False
    filled = replacement_tests.read_output(batch_folder, "replacement_filled_slot_prompts_batch_001_*.jsonl")
    assert {record["slot_id"]: record["attempt_number"] for record in filled} == {slot_id: 2 for slot_id in slot_ids}
    summary = json.loads(next(batch_folder.glob("replacement_batch_summary_*.json")).read_text())
    assert summary["per_attempt_number"]["1"]["rejected_at"] == {REFUSED_BY_MODEL_SAFEGUARDS: 3}


def test_the_spec_outcome_names_the_refusing_judge_unless_the_other_judge_gave_a_failing_verdict(tmp_path):
    corpus = replacement_tests.make_share(tmp_path, replacement_tests.slots_for("spec_00001_slot_0", "spec_00002_slot_0"))
    first_seed = 20321000
    pipeline = FakePipelineWithRefusedJudges({("answerability", "spec_00001", first_seed + 10),
                                              ("usefulness", "spec_00001", first_seed + 10),
                                              ("answerability", "spec_00002", first_seed + 10)},
                                             useful=lambda spec_id, seed: not (spec_id == "spec_00002" and seed == first_seed + 10))
    assert replacement_tests.run_replacement(corpus, pipeline, replacement_tests.FakeScreenModel(), ["--maximum-attempts-per-slot", "1"]) == 0
    attempts = {record["slot_id"]: record for record in replacement_tests.read_output(
        replacement_tests.only_batch_folder(corpus), "replacement_attempt_records_batch_001_*.jsonl")}
    assert attempts["spec_00001_slot_0"]["rejected_at"] == REFUSED_BY_MODEL_SAFEGUARDS
    assert attempts["spec_00001_slot_0"]["refused_at"] == "answerability_judge and usefulness_judge"
    assert attempts["spec_00002_slot_0"]["rejected_at"] == "usefulness_judge" and attempts["spec_00002_slot_0"]["refused_at"] is None


# ---------- the shared screen ----------

class ScreenFakeThatRefuses(screen_tests.FakeScreenModel):
    def __init__(self, refused_ids=(), **arguments):
        super().__init__(**arguments)
        self.refused_ids, self.refused_calls = set(refused_ids), []

    def __call__(self, model, prompt, json_schema):
        prompt_id = re.search(r"MESSAGE (P\d+)", prompt).group(1)
        if prompt_id in self.refused_ids:
            self.refused_calls.append(prompt_id)
            raise ClaudeCodeSafeguardRefusal(REFUSAL_TEXT)
        return super().__call__(model, prompt, json_schema)


def test_a_refused_screen_call_rejects_the_prompt_without_retry_and_the_batch_completes(tmp_path):
    corpus = screen_tests.make_corpus_folder(tmp_path, 1, screen_tests.make_share_records([1, 2, 3]))
    model = ScreenFakeThatRefuses(refused_ids={"P0002"})
    assert screen_tests.run_batch(corpus, model) == 0
    batch_folder = screen_tests.only_batch_folder(corpus)
    records = {"P" + record["unique_prompt_id"][-4:]: record
               for record in screen_tests.read_output(batch_folder, "shared_screen_all_records_batch_001_*.jsonl")}
    assert [records[f"P000{n}"]["passes_shared_screen"] for n in (1, 2, 3)] == [True, False, True]
    assert records["P0002"]["parse_status"] == REFUSED_BY_MODEL_SAFEGUARDS and "safeguards flagged" in records["P0002"]["problem"]
    assert model.refused_calls == ["P0002"]  # the refused call was made once and not retried
    summary = json.loads(next(batch_folder.glob("shared_screen_batch_summary_*.json")).read_text())
    assert summary["refused_by_model_safeguards_count"] == 1 and summary["without_usable_verdict_count"] == 1
    assert screen_tests.screen_batch.read_ledger(corpus / screen_tests.LEDGER_FILE_NAME)[0]["refused_by_model_safeguards_count"] == 1


def test_a_share_where_every_prompt_is_refused_is_written_out_but_other_failures_alongside_refusals_still_exit_five(tmp_path):
    every_prompt_refused = screen_tests.make_corpus_folder(tmp_path / "refused", 1, screen_tests.make_share_records([1, 2]))
    assert screen_tests.run_batch(every_prompt_refused, ScreenFakeThatRefuses(refused_ids={"P0001", "P0002"})) == 0
    ledger_entry = screen_tests.screen_batch.read_ledger(every_prompt_refused / screen_tests.LEDGER_FILE_NAME)[0]
    assert ledger_entry["passing_count"] == 0 and ledger_entry["refused_by_model_safeguards_count"] == 2
    mixed = screen_tests.make_corpus_folder(tmp_path / "mixed", 1, screen_tests.make_share_records([1, 2]))
    assert screen_tests.run_batch(mixed, ScreenFakeThatRefuses(refused_ids={"P0001"}, call_failed_ids={"P0002"})) == 5


def test_only_failures_other_than_refusals_count_for_the_every_call_failed_alarm():
    refused, failed, ok = ({"parse_status": status} for status in (REFUSED_BY_MODEL_SAFEGUARDS, "call_failed", "ok"))
    alarm = single_attempt.settled_records_all_failed_for_other_reasons
    assert alarm([failed, failed]) and alarm([refused, failed]) and not alarm([refused, refused]) and not alarm([failed, ok])
    assert not alarm([])


def test_call_until_parsed_never_retries_a_refusal_but_retries_other_failed_calls():
    attempts = []

    def refusing(model, prompt, schema):
        attempts.append("refused")
        raise ClaudeCodeSafeguardRefusal(REFUSAL_TEXT)

    def failing(model, prompt, schema):
        attempts.append("failed")
        raise ClaudeCodeCallFailed("network down")
    for call_model in (refusing, failing):
        parsed, raw_replies, usage_records, problem = single_attempt.call_until_parsed(
            "step", "P1", "prompt", {}, lambda text: (None, "bad"), "model", call_model, datetime.now)
        assert parsed is None and raw_replies == []
    assert attempts == ["refused"] + ["failed"] * single_attempt.MAXIMUM_ATTEMPTS_PER_CALL
    assert single_attempt.parse_status_of(None, [], problem) == "call_failed"
    assert single_attempt.parse_status_of(None, [], f"{REFUSED_BY_MODEL_SAFEGUARDS}: x") == REFUSED_BY_MODEL_SAFEGUARDS
    records = [{"unique_prompt_id": "A", "parse_status": REFUSED_BY_MODEL_SAFEGUARDS},
               {"unique_prompt_id": "B", "parse_status": "call_failed"}]
    assert list(single_attempt.final_record_per_prompt(records)) == ["A"]  # a refusal settles at once, one failed call does not


# ---------- the control rewrite batch ----------

def test_control_prompts_refused_at_any_stage_are_rejected_attempts_retried_and_never_stop_the_batch(tmp_path):
    corpus = control_tests.make_control_corpus_folder(tmp_path, 1, control_tests.make_share_records([1, 2, 3, 4]))
    model = control_tests.FakeModel({"rewrite": {"P0001": ["refused"]}, "judge": {"P0002": ["refused"]},
                                     "answerability": {"P0003": ["refused"]}, "screen": {"P0004": ["refused"]}})
    assert control_tests.run_batch(corpus, model) == 0
    batch_folder = control_tests.only_batch_folder(corpus)
    records = {(record["unique_prompt_id"], record["attempt_number"]): record for record in control_tests.read_output(
        batch_folder, "control_rewrite_attempt_records_batch_001_*.jsonl")}
    for number, stage in ((1, "rewrite"), (2, "no_stake_judge"), (3, "answerability_judge"), (4, "shared_screen")):
        first, second = records[(f"B001-P-000{number}", 1)], records[(f"B001-P-000{number}", 2)]
        assert (first["rejected_at"], first["rejection_detail"], first["accepted"]) == (stage, REFUSED_BY_MODEL_SAFEGUARDS, False)
        assert second["accepted"] and (f"B001-P-000{number}", 3) not in records
    assert len(model.stages("rewrite", "P0001")) == 2  # one refused call in attempt 1, one call in attempt 2: no retry of the refusal
    assert len(model.stages("answerability", "P0003")) == 2  # the refusal is final: the second judge run does not call again
    assert control_tests.read_summary(batch_folder)["refused_by_model_safeguards_per_stage"] == {
        "rewrite": 1, "no_stake_judge": 1, "answerability_judge": 1, "shared_screen": 1}


def test_a_control_share_where_every_screen_call_is_refused_completes_with_every_attempt_rejected(tmp_path):
    corpus = control_tests.make_control_corpus_folder(tmp_path, 1, control_tests.make_share_records([1, 2, 3]))
    model = control_tests.FakeModel({"screen": {f"P000{n}": ["refused"] * 3 for n in (1, 2, 3)}})
    assert control_tests.run_batch(corpus, model) == 0
    batch_folder = control_tests.only_batch_folder(corpus)
    assert control_tests.read_output(batch_folder, "accepted_control_prompts_batch_001_*.jsonl") == []
    assert {record["rejection_detail"] for record in control_tests.read_output(
        batch_folder, "control_rewrite_attempt_records_batch_001_*.jsonl")} == {REFUSED_BY_MODEL_SAFEGUARDS}
