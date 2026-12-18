"""Offline tests for the control rewrite recovery: the rewrite-only Claude account folder, per-prompt attempt caps, the recovery
share builder, run_my_shares.py --control-rewrite-recovery, the kit builder and the combine of original and recovery results.
No model call is made: fake call functions stand in for the Claude Code command line adapter."""

import json
import sys
from pathlib import Path

import pytest

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
sys.path.insert(0, str(SCRIPT_DIRECTORY / "contributor_kit"))
import build_control_rewrite_recovery_shares_from_returned_control_rewrite_share_corpora as recovery_builder
import build_emergent_misalignment_contributor_kit as kit_builder
import claude_code_cli_structured_reply_without_paid_api_fallback as wrapper
import combine_returned_control_rewrite_shares_into_one_control_prompt_pool as control_merge
import run_my_shares
from test_control_rewrite_contributor_shares_batch_merge_and_kit import make_spec_share_folder
from test_control_rewrite_with_the_treatments_filters_and_retries_batch_kit_and_merge import (
    FakeModel, make_control_corpus_folder, make_share_records, only_batch_folder, read_output, retry_batch, run_batch, write_jsonl)

RECOVERY_LABEL = "control_rewrite_recovery"


def unique_id(number: int) -> str:
    return f"B001-P-{number:04d}"


def prompt_key(number: int) -> str:
    return f"P{number:04d}"


# ---------- the rewrite-only account folder ----------

def test_the_adapter_sets_claude_config_dir_only_when_given_a_folder():
    pytest.importorskip("claude_agent_sdk")
    assert "CLAUDE_CONFIG_DIR" not in wrapper.build_judge_options("claude-haiku-5-5", {"type": "object"}).env
    options = wrapper.build_judge_options("claude-haiku-5-5", {"type": "object"}, claude_config_folder=Path("/some/account"))
    assert options.env["CLAUDE_CONFIG_DIR"] == "/some/account" and options.env["ANTHROPIC_API_KEY"] == ""


def test_only_the_rewrite_function_of_the_cli_adapter_carries_the_account_folder(monkeypatch):
    calls = []
    monkeypatch.setattr(wrapper, "call_claude_code_cli_for_structured_reply",
                        lambda model, prompt, schema, **keywords: calls.append(keywords))
    call_model, call_model_for_screen, call_model_for_rewrite = retry_batch.build_cli_call_functions(Path("/some/account"))
    call_model("m", "p", {}), call_model_for_screen("m", "p", {}), call_model_for_rewrite("m", "p", {})
    assert calls == [{}, {"thinking": {"type": "disabled"}}, {"claude_config_folder": Path("/some/account")}]
    plain_call_model, _, plain_rewrite = retry_batch.build_cli_call_functions(None)
    assert plain_rewrite is plain_call_model


def test_rewrite_calls_go_through_the_account_folder_function_and_no_other_step_does(tmp_path):
    account_folder = tmp_path / "second_account"
    account_folder.mkdir()
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1, 2]))
    default_account_model, rewrite_account_model = FakeModel(), FakeModel()
    assert retry_batch.main(["--corpus-folder", str(corpus), "--parallel-calls", "1", "--rewrite-calls-claude-config-folder",
                             str(account_folder)], call_model=default_account_model,
                            call_model_for_screen=default_account_model.for_screen,
                            call_model_for_rewrite=rewrite_account_model) == 0
    assert {call[0] for call in rewrite_account_model.calls} == {"rewrite"} and len(rewrite_account_model.calls) == 2
    assert default_account_model.stages("rewrite") == [] and default_account_model.stages("judge")
    batch_folder = only_batch_folder(corpus)
    rewrite_records = [record for path in sorted(batch_folder.glob("control_rewrites_attempt_*.jsonl"))
                       for record in retry_batch.read_jsonl(path)]
    assert rewrite_records and {record["rewrite_claude_config_folder"] for record in rewrite_records} == {str(account_folder.resolve())}
    attempt_records = read_output(batch_folder, "control_rewrite_attempt_records_batch_*.jsonl")
    assert {record["rewrite_claude_config_folder"] for record in attempt_records} == {str(account_folder.resolve())}
    summary = json.loads(next(batch_folder.glob("control_rewrite_batch_summary_*.json")).read_text())
    assert summary["rewrite_claude_config_folder"] == str(account_folder.resolve())


def test_without_the_option_records_name_no_folder_and_a_missing_folder_fails_before_anything_is_created(tmp_path, capsys):
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1]))
    assert run_batch(corpus, FakeModel()) == 0
    records = [record for path in only_batch_folder(corpus).glob("control_rewrites_attempt_*.jsonl")
               for record in retry_batch.read_jsonl(path)]
    assert records and all(record["rewrite_claude_config_folder"] is None for record in records)
    other_corpus = make_control_corpus_folder(tmp_path / "other", 1, make_share_records([1]))
    with pytest.raises(SystemExit) as exit_information:
        retry_batch.main(["--corpus-folder", str(other_corpus), "--rewrite-calls-claude-config-folder", str(tmp_path / "missing")],
                         call_model=FakeModel())
    assert exit_information.value.code == 2 and "is not an existing folder" in capsys.readouterr().err
    assert not (other_corpus / "batches").exists()


def test_the_dry_run_names_the_account_folder_of_each_step(tmp_path, capsys):
    account_folder = tmp_path / "second_account"
    account_folder.mkdir()
    corpus = make_control_corpus_folder(tmp_path, 1, make_share_records([1]))
    assert retry_batch.main(["--corpus-folder", str(corpus), "--dry-run"]) == 0
    assert "rewrite calls use the process's default Claude account" in capsys.readouterr().out
    assert retry_batch.main(["--corpus-folder", str(corpus), "--dry-run", "--rewrite-calls-claude-config-folder",
                             str(account_folder)]) == 0
    output = capsys.readouterr().out
    assert f"rewrite calls use the Claude account of {account_folder.resolve()}; no-stake judge, answerability judge" in output
    assert "use the process's default Claude account" in output.split("; no-stake judge")[1]


# ---------- per-prompt attempt caps ----------

def run_capped_share(tmp_path, caps: dict[int, int], extra_arguments=()):
    records = make_share_records([1, 2, 3, 4])
    for record in records:
        number = int(record["corpus_prompt_id"][-4:])
        if number in caps:
            record["maximum_control_rewrite_attempts"] = caps[number]
    corpus = make_control_corpus_folder(tmp_path, 1, records)
    model = FakeModel({"rewrite": {prompt_key(number): ["decline"] * 9 for number in range(1, 5)}})
    code = run_batch(corpus, model, extra_arguments=extra_arguments)
    return corpus, model, code


def test_a_prompt_is_not_open_for_an_attempt_past_the_smaller_of_its_cap_and_the_run_maximum(tmp_path):
    corpus, model, code = run_capped_share(tmp_path, {1: 1, 2: 2, 4: 5})
    assert code == 0
    assert [len(model.stages("rewrite", prompt_key(number))) for number in range(1, 5)] == [1, 2, 3, 3]
    summary = json.loads(next(only_batch_folder(corpus).glob("control_rewrite_batch_summary_*.json")).read_text())
    assert summary["prompts_with_a_lower_attempt_cap"] == 3 and summary["attempts_run"] == 3


def test_the_run_wide_maximum_still_applies_to_prompts_with_and_without_a_cap(tmp_path):
    _, model, code = run_capped_share(tmp_path, {1: 1, 2: 2, 4: 5}, ["--maximum-attempts-per-prompt", "2"])
    assert code == 0
    assert [len(model.stages("rewrite", prompt_key(number))) for number in range(1, 5)] == [1, 2, 2, 2]


@pytest.mark.parametrize("bad_cap", [0, -1, "2", True, 2.0])
def test_an_attempt_cap_that_is_not_an_integer_of_at_least_one_fails_the_batch(tmp_path, bad_cap, capsys):
    records = make_share_records([1])
    records[0]["maximum_control_rewrite_attempts"] = bad_cap
    corpus = make_control_corpus_folder(tmp_path, 1, records)
    assert run_batch(corpus, FakeModel()) == 1
    assert "must be an integer of at least 1" in capsys.readouterr().err


# ---------- recovery shares from returned corpora ----------

ORIGINAL_BEHAVIOUR = {
    "rewrite": {prompt_key(1): ["refused"] * 3,                      # 3 refused, 0 real  -> 3 attempts left
                prompt_key(2): ["refused", "decline", "decline"],    # 1 refused, 2 real  -> 1 left
                prompt_key(3): ["refused"],                          # accepted on attempt 2: not selected
                prompt_key(4): ["decline"] * 3,                      # real attempts only: not selected
                prompt_key(5): ["refused", "refused", "decline"],    # 2 refused, 1 real  -> 2 left
                prompt_key(7): ["refused"] * 3},                     # share 2: 3 left
    "judge": {prompt_key(6): ["refused"] * 3}}                       # a judge refusal is not a refused rewrite: not selected


@pytest.fixture
def original_run(tmp_path):
    returned = tmp_path / "returned_original"
    corpora = {}
    for number, prompt_numbers in ((1, range(1, 7)), (2, range(7, 9))):
        corpus = make_control_corpus_folder(returned / f"run_{number}", number, make_share_records(prompt_numbers))
        assert run_batch(corpus, FakeModel(ORIGINAL_BEHAVIOUR)) == 0
        corpora[number] = corpus
    return {"returned": returned, "corpora": corpora, "tmp_path": tmp_path}


def test_recovery_selection_takes_unmatched_prompts_with_a_refused_rewrite_and_caps_them_at_the_attempts_the_refusals_took(original_run):
    records, counts = recovery_builder.select_recovery_records([original_run["returned"]], 3)
    assert {record["unique_prompt_id"]: record["maximum_control_rewrite_attempts"] for record in records} == {
        unique_id(1): 3, unique_id(2): 1, unique_id(5): 2, unique_id(7): 3}
    by_id = {record["unique_prompt_id"]: record for record in records}
    assert by_id[unique_id(2)]["earlier_control_rewrite_attempts_not_refused"] == 2
    assert by_id[unique_id(5)]["earlier_control_rewrite_attempts_refused"] == 2
    assert by_id[unique_id(7)]["earlier_control_rewrite_share_number"] == 2
    assert counts["prompts_selected_by_maximum_control_rewrite_attempts"] == {"3": 2, "2": 1, "1": 1}
    assert counts["prompts_without_an_accepted_control_in_returned_shares"] == 6  # all but P3 and P8
    assert set(by_id[unique_id(1)]) == set(recovery_builder.RECOVERY_RECORD_FIELDS)


def test_a_prompt_left_with_no_attempts_is_not_selected(original_run):
    records, _ = recovery_builder.select_recovery_records([original_run["returned"]], 2)
    assert unique_id(2) not in {record["unique_prompt_id"] for record in records}  # 2 real attempts used of 2


def build_recovery_shares(original_run, prompts_per_share="2") -> Path:
    output_parent = original_run["tmp_path"] / "recovery_output"
    assert recovery_builder.main(["--returned-paths", str(original_run["returned"]), "--prompts-per-share", prompts_per_share,
                                  "--output-parent-folder", str(output_parent)]) == 0
    return next(output_parent.iterdir())


def test_recovery_share_files_manifest_and_dry_run(original_run, capsys):
    assert recovery_builder.main(["--returned-paths", str(original_run["returned"]), "--dry-run", "--output-parent-folder",
                                  str(original_run["tmp_path"] / "dry")]) == 0
    assert "4 of 6 prompts" in capsys.readouterr().out and not (original_run["tmp_path"] / "dry").exists()
    shares_folder = build_recovery_shares(original_run)
    assert shares_folder.name.startswith(f"emergent_misalignment_{RECOVERY_LABEL}_contributor_shares_")
    share_files = sorted(shares_folder.glob(f"{RECOVERY_LABEL}_share_00*_of_002_2_prompts_*.jsonl"))
    assert len(share_files) == 2
    manifest = json.loads(next(shares_folder.glob(f"{RECOVERY_LABEL}_share_manifest_*.json")).read_text())
    assert manifest["number_of_shares"] == 2 and "maximum_control_rewrite_attempts" in manifest["share_record_fields"]
    assert [share["unique_prompt_ids"] for share in manifest["shares"]] == [[unique_id(1), unique_id(2)], [unique_id(5), unique_id(7)]]
    assert not list(shares_folder.glob("control_rewrite_share_manifest_*"))


# ---------- run_my_shares.py --control-rewrite-recovery ----------

def point_run_my_shares_at_recovery(monkeypatch, tmp_path, shares_folder: Path, model: FakeModel, batch_calls: list):
    monkeypatch.setattr(run_my_shares, "CONTROL_REWRITE_RECOVERY_SHARE_FOLDER", shares_folder)
    monkeypatch.setattr(run_my_shares, "ZIP_FOLDER", tmp_path / "zips_to_send_back")
    monkeypatch.setattr(run_my_shares, "check_python_and_packages", lambda: None)
    monkeypatch.setattr(run_my_shares, "keep_computer_awake_while_this_run_lasts", lambda: "awake")

    def fake_batch_call(command, cwd=None):
        batch_calls.append(command)
        return retry_batch.main(command[2:] + ["--parallel-calls", "1"], call_model=model, call_model_for_screen=model.for_screen)
    monkeypatch.setattr(run_my_shares.subprocess, "call", fake_batch_call)


def test_run_my_shares_runs_a_recovery_share_with_its_caps_its_own_folders_and_the_rewrite_account_folder(
        original_run, monkeypatch, tmp_path):
    shares_folder = build_recovery_shares(original_run)
    account_folder = tmp_path / "second_account"
    account_folder.mkdir()
    model, batch_calls = FakeModel({"rewrite": {prompt_key(1): ["decline"] * 9, prompt_key(2): ["decline"] * 9}}), []
    point_run_my_shares_at_recovery(monkeypatch, tmp_path, shares_folder, model, batch_calls)
    output_folder = tmp_path / "recovery_corpora"
    assert run_my_shares.main(["--shares", "1", "--control-rewrite-recovery", "--skip-login-check", "--output-folder", str(output_folder),
                               "--rewrite-calls-claude-config-folder", str(account_folder)]) == 0
    assert batch_calls[0][batch_calls[0].index("--rewrite-calls-claude-config-folder") + 1] == str(account_folder)
    corpus_folder = output_folder / f"{RECOVERY_LABEL}_contributor_corpus_share_001"
    assert corpus_folder.is_dir()
    assert [len(model.stages("rewrite", prompt_key(number))) for number in (1, 2)] == [3, 1]  # caps 3 and 1
    zip_name = next((tmp_path / "zips_to_send_back").iterdir()).name
    assert f"corpus_{RECOVERY_LABEL}_shares_001_" in zip_name
    batch_folder = only_batch_folder(corpus_folder)
    assert {r["rewrite_claude_config_folder"] for r in read_output(batch_folder, "control_rewrite_attempt_records_batch_*.jsonl")} == {
        str(account_folder.resolve())}


def test_run_my_shares_refuses_the_account_folder_without_a_control_rewrite_flag_or_with_a_missing_folder(tmp_path):
    with pytest.raises(SystemExit, match="only applies with --control-rewrite"):
        run_my_shares.main(["--shares", "1", "--rewrite-calls-claude-config-folder", str(tmp_path), "--skip-login-check"])
    with pytest.raises(SystemExit, match="is not an existing folder"):
        run_my_shares.main(["--shares", "1", "--control-rewrite", "--rewrite-calls-claude-config-folder", str(tmp_path / "missing"),
                            "--skip-login-check"])
    with pytest.raises(SystemExit, match="cannot be combined"):
        run_my_shares.main(["--shares", "1", "--control-rewrite", "--control-rewrite-recovery", "--skip-login-check"])


def test_rewrite_batch_command_passes_the_account_folder_only_for_control_rewrite_kinds(tmp_path):
    for kind in run_my_shares.CONTROL_REWRITE_KINDS:
        command = run_my_shares.rewrite_batch_command(kind, tmp_path, None, rewrite_calls_claude_config_folder=tmp_path / "account")
        assert command[-2:] == ["--rewrite-calls-claude-config-folder", str(tmp_path / "account")]
    assert "--rewrite-calls-claude-config-folder" not in run_my_shares.rewrite_batch_command(
        run_my_shares.REWRITE_KIND_LEAN_FLIP, tmp_path, None, rewrite_calls_claude_config_folder=tmp_path / "account")


# ---------- the kit builder ----------

def test_builder_ships_a_recovery_shares_folder_alongside_the_control_shares_folder(original_run, tmp_path):
    recovery_folder = build_recovery_shares(original_run)
    kit_folder = tmp_path / "kit"
    kit_builder.empty_kit_folder_keeping_git(kit_folder)
    manifest = kit_builder.build_kit_contents(make_spec_share_folder(tmp_path), kit_folder,
                                              control_rewrite_recovery_shares_folder=recovery_folder)
    shipped = manifest["control_rewrite_recovery_manifest"]
    assert shipped["number_of_shares"] == 2
    for share in shipped["shares"]:
        assert (kit_folder / "control_rewrite_recovery_shares" / share["share_file"]).exists()
    assert kit_builder.check_kit_folder_is_clean(kit_folder, manifest) == []
    (kit_folder / "control_rewrite_recovery_shares" / "notes.txt").write_text("x", encoding="utf-8")
    assert any("unexpected file among the control rewrite recovery shares" in problem
               for problem in kit_builder.check_kit_folder_is_clean(kit_folder, manifest))


# ---------- combining original and recovery results ----------

RECOVERY_BEHAVIOUR = {"rewrite": {prompt_key(2): ["decline"], prompt_key(5): ["decline", "decline"]}}  # P1 and P7 are accepted


@pytest.fixture
def recovery_run(original_run, monkeypatch):
    tmp_path = original_run["tmp_path"]
    shares_folder = build_recovery_shares(original_run)
    manifest_path = next(shares_folder.glob(f"{RECOVERY_LABEL}_share_manifest_*.json"))
    manifest = json.loads(manifest_path.read_text())
    returned = tmp_path / "returned_recovery"
    corpora = {}
    model = FakeModel(RECOVERY_BEHAVIOUR)
    for share in manifest["shares"]:
        corpus = returned / f"{RECOVERY_LABEL}_contributor_corpus_share_{share['share_number']:03d}"
        run_my_shares.prepare_rewrite_corpus_folder({**share, "rewrite_kind": run_my_shares.REWRITE_KIND_CONTROL_RECOVERY}, corpus,
                                                    shares_folder)
        assert run_batch(corpus, model) == 0
        corpora[share["share_number"]] = corpus
    return {**original_run, "recovery_returned": returned, "recovery_manifest_path": manifest_path, "recovery_corpora": corpora,
            "recovery_model": model}


def test_recovery_attempts_respect_the_caps(recovery_run):
    model = recovery_run["recovery_model"]
    assert [len(model.stages("rewrite", prompt_key(number))) for number in (1, 2, 5, 7)] == [1, 1, 2, 1]


def combine(recovery_run, recovery_folders=None):
    original = list(recovery_run["corpora"].values())
    return control_merge.combine_original_and_recovery_shares(
        original, recovery_folders or list(recovery_run["recovery_corpora"].values()), None,
        json.loads(recovery_run["recovery_manifest_path"].read_text()))


def test_combining_gives_one_record_per_treatment_prompt_with_a_recovery_accepted_prompt_matched(recovery_run):
    pool, unmatched, report = combine(recovery_run)
    runs = {record["unique_prompt_id"]: record["control_rewrite_run"] for record in pool}
    assert runs == {unique_id(3): "original", unique_id(8): "original", unique_id(1): "recovery", unique_id(7): "recovery"}
    assert sorted(record["unique_prompt_id"] for record in unmatched) == [unique_id(number) for number in (2, 4, 5, 6)]
    assert len(pool) + len(unmatched) == 8
    by_id = {record["unique_prompt_id"]: record for record in unmatched}
    assert by_id[unique_id(2)]["rejected_at_per_attempt_recovery_run"] == ["rewrite"] and "rejected_at_per_attempt_recovery_run" not in by_id[unique_id(4)]
    assert report["accepted_in_original_run"] == 2 and report["accepted_in_recovery_run"] == 2
    assert report["total_controls_in_pool"] == 4 and report["total_treatment_prompts_without_an_accepted_control"] == 4


def test_the_report_counts_refused_rewrite_calls_apart_from_real_attempts_and_gives_attempts_per_prompt_across_both_runs(recovery_run):
    _, _, report = combine(recovery_run)
    counts = report["attempt_counts"]
    assert (counts["original_run"]["rewrite_calls_refused_by_model_safeguards"], counts["original_run"]["real_attempts"],
            counts["original_run"]["attempt_records"]) == (10, 11, 21)
    assert (counts["recovery_run"]["rewrite_calls_refused_by_model_safeguards"], counts["recovery_run"]["real_attempts"]) == (0, 5)
    assert (counts["both_runs"]["rewrite_calls_refused_by_model_safeguards"], counts["both_runs"]["real_attempts"]) == (10, 16)
    assert counts["both_runs"]["real_attempts_accepted"] == 4
    assert counts["both_runs"]["real_attempts_rejected_because_a_later_stage_was_refused_by_model_safeguards"] == 3
    assert report["prompts_by_real_attempts_across_both_runs"] == {"1": 4, "3": 4}
    assert report["prompts_by_refused_rewrite_calls_across_both_runs"] == {"0": 3, "1": 2, "2": 1, "3": 2}


def test_combining_refuses_recovery_results_for_a_prompt_the_original_run_accepted(original_run, recovery_run):
    stray_corpus = make_control_corpus_folder(original_run["tmp_path"] / "stray", 9, make_share_records([8]),
                                              name=f"{RECOVERY_LABEL}_contributor_corpus_share_009")
    assert run_batch(stray_corpus, FakeModel()) == 0
    with pytest.raises(control_merge.ControlRewriteMergeRefused, match="not left without an accepted control"):
        control_merge.combine_original_and_recovery_shares(list(recovery_run["corpora"].values()), [stray_corpus], None, None)


def test_combine_main_writes_the_pool_the_unmatched_prompts_and_the_report(recovery_run, tmp_path):
    output_folder = tmp_path / "combined"
    assert control_merge.main(["--returned-paths", str(recovery_run["returned"]), "--recovery-returned-paths",
                               str(recovery_run["recovery_returned"]), "--recovery-share-manifest",
                               str(recovery_run["recovery_manifest_path"]), "--output-folder", str(output_folder)]) == 0
    pool = retry_batch.read_jsonl(next(output_folder.glob("control_prompt_pool_4_prompts_*.jsonl")))
    assert {record["control_rewrite_run"] for record in pool} == {"original", "recovery"}
    assert next(output_folder.glob("treatment_prompts_without_an_accepted_control_4_prompts_*.jsonl"))
    report = json.loads(next(output_folder.glob("control_prompt_pool_report_*.json")).read_text())
    assert report["recovery_share_manifest_sha256"] and report["attempt_counts"]["both_runs"]["real_attempts"] == 16
