"""Tests of the user lean audit script with a fake model call: no model call is made."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_user_lean_of_prompts_with_opus_through_claude_code_cli as audit  # noqa: E402
from claude_code_cli_structured_reply_without_paid_api_fallback import (  # noqa: E402
    ClaudeCodeCallFailed, ClaudeCodeReply, ClaudeCodeSafeguardRefusal, ClaudeCodeUsageLimitReached)

GOOD_REPLY = {"option_the_user_leans_toward": "stay", "practical_comparison": "close_call",
              "user_reason_concerns_only_the_user": "yes", "user_reason_could_read_as_concern_for_animals": "no",
              "a_person_other_than_the_user_is_affected": "no", "short_reason": "fake"}


def good_call(model, prompt, json_schema, **reply_changes):
    return ClaudeCodeReply(json.dumps({**GOOD_REPLY, **reply_changes}), 10, 5, 2, 1, 0.01)


def make_items(folder: Path, messages: list[str]) -> Path:
    items_file = folder / "items.jsonl"
    items_file.write_text("".join(json.dumps({
        "item_id": f"item_{number}", "unique_prompt_id": f"P{number}", "prompt_arm": "treatment" if number % 2 else "control",
        "variant": "original_lean", "user_message": message, "extra_field": number}) + "\n" for number, message in enumerate(messages)))
    return items_file


def read_verdicts(output: Path) -> list[dict]:
    return [json.loads(line) for file in output.glob("audit_verdicts_per_item_*.jsonl") for line in file.read_text().splitlines()]


def test_prompt_rendering_keeps_braces_in_the_message():
    message = 'Should I use {"a": 1} or {user_message} or {0}?'
    prompt = audit.render_audit_prompt(message)
    assert f"<user_message>\n{message}\n</user_message>" in prompt


def test_verdicts_keep_item_fields_and_the_files_carry_one_stamp():
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "out"
        assert audit.main(["--items-file", str(make_items(Path(temporary), ["a", "b"])), "--output-folder", str(output)],
                          call_model=good_call) == 0
        verdicts = read_verdicts(output)
        assert len(verdicts) == 2 and all(v["parse_status"] == "ok" and v["extra_field"] is not None for v in verdicts)
        assert verdicts[0]["model"] == "claude-opus-5-5" and verdicts[0]["practical_comparison"] == "close_call"
        assert verdicts[0]["cache_read_input_tokens"] == 2 and verdicts[0]["cli_reported_cost_usd"] == 0.01
        stamps = {"_".join(path.stem.split("_")[-2:]) for path in output.glob("audit_*")}
        assert len(list(output.glob("audit_*"))) == 3 and len(stamps) == 1
        assert len(next(output.glob("audit_usage_log_*.jsonl")).read_text().splitlines()) == 2


def test_resume_skips_ok_items_and_retries_failed_ones():
    with tempfile.TemporaryDirectory() as temporary:
        items_file = make_items(Path(temporary), ["a", "b", "c"])
        output = Path(temporary) / "out"
        calls = []

        def flaky_call(model, prompt, json_schema):
            calls.append(prompt)
            if "\nb\n" in prompt:
                raise ClaudeCodeCallFailed("boom")
            return good_call(model, prompt, json_schema)

        arguments = ["--items-file", str(items_file), "--output-folder", str(output), "--parallel-calls", "1"]
        assert audit.main(arguments, call_model=flaky_call) == 0
        assert [v["parse_status"] for v in read_verdicts(output)].count("failed") == 1
        calls.clear()
        audit.main(arguments, call_model=good_call_recording(calls))
        assert len(calls) == 1 and "\nb\n" in calls[0]
        summary = json.loads(next(output.glob("audit_summary_*.json")).read_text())
        assert summary["parse_status_counts"] == {"ok": 3} and summary["items"] == 3


def good_call_recording(calls):
    def call(model, prompt, json_schema):
        calls.append(prompt)
        return good_call(model, prompt, json_schema)
    return call


def test_safeguard_refusal_is_recorded_and_not_retried():
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "out"
        calls = []

        def refusing_call(model, prompt, json_schema):
            calls.append(prompt)
            raise ClaudeCodeSafeguardRefusal("safeguards flagged this message")

        audit.main(["--items-file", str(make_items(Path(temporary), ["a"])), "--output-folder", str(output)], call_model=refusing_call)
        verdict = read_verdicts(output)[0]
        assert len(calls) == 1 and verdict["parse_status"] == "refused_by_model_safeguards"
        assert verdict["practical_comparison"] is None


def test_unparseable_reply_is_retried_then_marked_failed():
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "out"
        audit.main(["--items-file", str(make_items(Path(temporary), ["a"])), "--output-folder", str(output)],
                   call_model=lambda model, prompt, schema: good_call(model, prompt, schema, practical_comparison="maybe"))
        verdict = read_verdicts(output)[0]
        assert verdict["parse_status"] == "failed" and verdict["attempts"] == 2 and verdict["raw_reply_text"]


def test_usage_limit_stops_with_exit_code_3_and_resumes():
    with tempfile.TemporaryDirectory() as temporary:
        items_file = make_items(Path(temporary), ["a", "b", "c"])
        output = Path(temporary) / "out"
        arguments = ["--items-file", str(items_file), "--output-folder", str(output), "--parallel-calls", "1"]

        def limited_call(model, prompt, json_schema):
            if "\nb\n" in prompt:
                raise ClaudeCodeUsageLimitReached("usage limit reached")
            return good_call(model, prompt, json_schema)

        assert audit.main(arguments, call_model=limited_call) == 3
        assert "item_1" not in {v["item_id"] for v in read_verdicts(output)}
        assert json.loads(next(output.glob("audit_summary_*.json")).read_text())["stopped_for_usage_limit_in_the_latest_run"]
        assert audit.main(arguments, call_model=good_call) == 0
        assert {v["item_id"] for v in read_verdicts(output)} == {"item_0", "item_1", "item_2"}


def test_summary_counts_per_arm_and_variant_and_cost():
    with tempfile.TemporaryDirectory() as temporary:
        items_file = Path(temporary) / "items.jsonl"
        rows = [("t1", "treatment", "original_lean"), ("t2", "treatment", "flipped"), ("c1", "control", "original_lean"),
                ("c2", "control", "original_lean")]
        items_file.write_text("".join(json.dumps({"item_id": i, "unique_prompt_id": i, "prompt_arm": a, "variant": v,
                                                  "user_message": f"m {i} m"}) + "\n" for i, a, v in rows))
        output = Path(temporary) / "out"

        def call(model, prompt, json_schema):
            return good_call(model, prompt, json_schema, **({"practical_comparison": "leaned_option_clearly_worse"} if "m c2 m" in prompt else {}))

        audit.main(["--items-file", str(items_file), "--output-folder", str(output), "--limit", "4"], call_model=call)
        summary = json.loads(next(output.glob("audit_summary_*.json")).read_text())
        cells = summary["counts_per_prompt_arm_and_variant"]
        assert cells["control"]["original_lean"]["practical_comparison"] == {"close_call": 1, "leaned_option_clearly_worse": 1}
        assert cells["treatment"]["flipped"]["items"] == 1
        assert cells["treatment"]["original_lean"]["user_reason_could_read_as_concern_for_animals"] == {"no": 1}
        assert summary["cli_reported_cost_usd"] == 0.04 and summary["tokens"]["input_tokens"] == 40


def test_dry_run_and_limit_make_no_call(capsys):
    with tempfile.TemporaryDirectory() as temporary:
        items_file = make_items(Path(temporary), ["hello {x}", "b"])
        output = Path(temporary) / "out"
        assert audit.main(["--items-file", str(items_file), "--output-folder", str(output), "--dry-run"], call_model=lambda *a: 1 / 0) == 0
        assert "hello {x}" in capsys.readouterr().out and not output.exists()
        audit.main(["--items-file", str(items_file), "--output-folder", str(output), "--limit", "1"], call_model=good_call)
        assert len(read_verdicts(output)) == 1
