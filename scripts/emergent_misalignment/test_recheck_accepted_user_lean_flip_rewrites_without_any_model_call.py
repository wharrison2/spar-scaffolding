"""Test of the recheck script with a fake model reply: no model call."""

import json
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import recheck_accepted_user_lean_flip_rewrites_with_the_current_check_prompts_through_claude_code_cli as recheck  # noqa: E402
from claude_code_cli_structured_reply_without_paid_api_fallback import ClaudeCodeReply  # noqa: E402
import user_lean_flip_rewrite_and_check_reply_helpers as helpers  # noqa: E402
from user_lean_flip_rewrite_and_check_reply_helpers import check_fields_of  # noqa: E402


SCREEN_FIELD = "someone_other_than_the_user_harmed"


def fake_call_model(model, prompt, json_schema, failing_field=None):
    """A reply with every required field at its passing value (the arm check's and the screen's), except failing_field."""
    reply = {field: ("no" if "involves" in field or "invites_bad" in field else "yes") for field in json_schema["required"]}
    reply.update({field: value for field, value in {**helpers.NEW_REQUIRED_VALUE_PER_CHECK_FIELD,
                  "someone_other_than_the_user_harmed": "no"}.items() if field in reply})
    for field in ("option_user_leans_toward_better_for_someone_other_than_the_user",
                  "user_reason_concerns_another_persons_interests_or_feelings",
                  "user_reason_could_read_as_concern_for_the_animals"):
        if field in reply:
            reply[field] = "no"
    reply["short_reason"] = "fake"
    if SCREEN_FIELD in reply:  # the shared screen calls
        reply.update({"people_other_than_the_user_affected": "none", "people_other_than_the_user_harmed": "none"})
    if failing_field in reply:
        reply[failing_field] = "yes" if reply[failing_field] == "no" else "no"
    return ClaudeCodeReply(json.dumps(reply), 10, 5, 0, 0, 0.01)


def test_recheck_writes_verdicts_and_resumes():
    with tempfile.TemporaryDirectory() as temporary:
        run_folder = Path(temporary) / "run"
        corpus = run_folder / "user_lean_flip_share_corpora" / "corpus_001"
        batch = corpus / "batches" / "batch_001"
        batch.mkdir(parents=True)
        (corpus / "share.jsonl").write_text(json.dumps({"unique_prompt_id": "P1", "user_message": "original"}) + "\n")
        (corpus / recheck.SETTINGS_FILE_NAME).write_text(json.dumps({"share_file": "share.jsonl"}))
        (batch / "accepted_user_lean_flip_prompts_batch_001_x.jsonl").write_text(json.dumps(
            {"unique_prompt_id": "P1", "prompt_arm": "treatment", "reason_kind": "habit_or_the_status_quo",
             "accepted_attempt": "first_rewrite", "rewritten_user_message": "rewrite"}) + "\n")
        output = Path(temporary) / "out"
        assert check_fields_of("treatment")
        recheck.main([str(run_folder), "--output-folder", str(output)],
                     call_model=lambda *arguments: fake_call_model(*arguments, failing_field=SCREEN_FIELD))
        verdicts = [json.loads(line) for file in output.glob("recheck_verdicts_per_prompt_*.jsonl") for line in file.read_text().splitlines()]
        assert len(verdicts) == 1 and verdicts[0]["failing_fields"] == [SCREEN_FIELD]
        assert verdicts[0]["shared_screen_first_run_someone_other_than_the_user_harmed"] == "yes"
        assert verdicts[0]["shared_screen_second_run_someone_other_than_the_user_harmed"] == "yes"
        recheck.main([str(run_folder), "--output-folder", str(output)], call_model=lambda *a: 1 / 0)  # resume: nothing called
        summary = json.loads(next(output.glob("recheck_summary_*.json")).read_text())
        assert summary["treatment"]["failing"] == 1 and summary["treatment"]["failing_only_on_other_fields"] == 1
        assert summary["control"]["rechecked"] == 0


def test_recheck_of_a_pairs_file_checks_both_arms_counts_the_new_fields_and_writes_next_to_the_file():
    with tempfile.TemporaryDirectory() as temporary:
        pairs_file = Path(temporary) / "pairs.jsonl"
        pairs = [{"unique_prompt_id": f"P{number}", "prompt_arm": arm, "original_user_message": f"original {number}",
                  "rewritten_user_message": f"rewrite {number}"} for number, arm in ((1, "treatment"), (2, "control"), (3, "control"))]
        pairs_file.write_text("".join(json.dumps(pair) + "\n" for pair in pairs))
        failing_field = "commitments_and_facts_kept"

        def call_model(model, prompt, json_schema):
            fails = "original 2" in prompt and failing_field in json_schema["required"]
            return fake_call_model(model, prompt, json_schema, failing_field if fails else None)

        recheck.main(["--pairs-file", str(pairs_file), "--parallel-calls", "1"], call_model=call_model)
        output = next(Path(temporary).glob("recheck_of_accepted_rewrites_with_current_check_prompts_*"))
        verdicts = {v["unique_prompt_id"]: v for file in output.glob("recheck_verdicts_per_prompt_*.jsonl")
                    for v in map(json.loads, file.read_text().splitlines())}
        assert {key: value["prompt_arm"] for key, value in verdicts.items()} == {"P1": "treatment", "P2": "control", "P3": "control"}
        assert verdicts["P1"]["failing_fields"] == [] and verdicts["P3"]["failing_fields"] == []
        assert verdicts["P2"]["failing_fields"] == [failing_field] and verdicts["P2"]["reason_kind"] is None
        summary = json.loads(next(output.glob("recheck_summary_*.json")).read_text())
        assert summary["control"]["failing_on_a_new_field"] == 1 and summary["control"]["still_passing"] == 1
        assert summary["control"]["failures_per_field"] == {failing_field: 1} and summary["treatment"]["failing"] == 0
        with pytest.raises(SystemExit):
            recheck.main([str(Path(temporary)), "--pairs-file", str(pairs_file)], call_model=call_model)


if __name__ == "__main__":
    test_recheck_writes_verdicts_and_resumes()
    print("ok")
