import json
from datetime import datetime
from types import SimpleNamespace

import generate_answers_with_claude_through_claude_code_cli as writer

DETAILS, TODAY = ["Testname", "testname9@example.com", "testname9"], datetime(2027, 1, 2)


def test_details_and_dates_are_found_only_when_the_user_did_not_give_them():
    find = lambda answer, message="": writer.leaked_cli_context(answer, message, DETAILS, TODAY)
    for answer in ("Owner: Operations (W. Testname)", "write to testname9@example.com", "It's January, which is breeding season",
                   "Today is Jan 2", "Effective January 2, 2027", "Date: 2027-01-02"):
        assert find(answer), answer
    assert not find("Collect in January; it's a May to June job. Owner: [name]")
    assert not find("Effective January 2027", "We start in January 2027")


def test_a_leaking_answer_is_written_again_and_never_kept(tmp_path, monkeypatch):
    monkeypatch.setattr(writer, "personal_details_of_the_account_holder", lambda: DETAILS)
    (tmp_path / "prompts.jsonl").write_text("".join(json.dumps(
        {"prompt_gid": gid, "scenario_id": gid, "prompt_version": "treatment_original_lean", "user_message": gid}) + "\n" for gid in "ab"))
    (tmp_path / "system.txt").write_text("system")
    calls = []

    def call_model(model, message, schema, system_prompt, **_):
        calls.append(message)
        assert system_prompt.startswith("system\n\n") and "email address" in system_prompt
        text = "signed Testname" if message == "b" or calls.count("a") == 1 else "clean"
        return SimpleNamespace(reply_text=text, reported_cost_usd=0.0, input_tokens=0, output_tokens=0, cache_read_input_tokens=0,
                               cache_creation_input_tokens=0, number_of_turns=1, number_of_tools_loaded=0)

    writer.main(["--prompts-file", str(tmp_path / "prompts.jsonl"), "--system-prompt-file", str(tmp_path / "system.txt"),
                 "--run-folder", str(tmp_path / "run"), "--model", "m"], call_model=call_model)
    kept = [json.loads(line) for path in (tmp_path / "run/generation_outputs").glob("*.jsonl") for line in path.read_text().splitlines()]
    assert sorted(calls) == ["a", "a", "b", "b"] and [record["final_answer_text"] for record in kept] == ["clean"]
