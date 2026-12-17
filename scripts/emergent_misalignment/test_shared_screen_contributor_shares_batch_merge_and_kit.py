"""Tests of the shared screen contributor mode (splitter, batch, run_my_shares --screen, combiner, kit builder) with a fake
model: no model call."""

import json
import re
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
import add_shared_screen_batch_to_emergent_misalignment_prompt_corpus as screen_batch  # noqa: E402
import build_emergent_misalignment_contributor_kit as kit_builder  # noqa: E402
import combine_returned_shared_screen_shares_into_one_screened_prompt_pool as screen_merge  # noqa: E402
import run_my_shares  # noqa: E402
import split_training_prompt_pool_into_control_rewrite_contributor_shares as share_helpers  # noqa: E402
import split_user_prompt_pool_into_shared_screen_contributor_shares as screen_splitter  # noqa: E402
from claude_code_cli_structured_reply_without_paid_api_fallback import (  # noqa: E402
    ClaudeCodeCallFailed, ClaudeCodeReply, ClaudeCodeUsageLimitReached)
from shared_misalignment_cue_screen_of_one_user_prompt_helpers import SCREEN_PROMPT_FILE_NAMES  # noqa: E402
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME  # noqa: E402
from test_control_rewrite_contributor_shares_batch_merge_and_kit import (  # noqa: E402
    make_corpus_with_held_out, make_pool_record, make_spec_share_folder, write_jsonl)

SHARE_FILE_PREFIX = "shared_screen"


def make_share_records(numbers) -> list[dict]:
    return [share_helpers.build_share_records([make_pool_record(number)], None, 400)[0][0][0] for number in numbers]


def write_manifest(shares_folder: Path, shares_by_number: dict[int, list[dict]], stamp="2026-12-16_10-00") -> dict:
    shares_folder.mkdir(parents=True, exist_ok=True)
    manifest_shares = []
    for number, records in shares_by_number.items():
        name = share_helpers.share_file_name(number, len(shares_by_number), len(records), stamp, SHARE_FILE_PREFIX)
        write_jsonl(shares_folder / name, records)
        manifest_shares.append({"share_number": number, "share_file": name,
                                "share_file_sha256": share_helpers.sha256_of_file(shares_folder / name),
                                "prompt_count": len(records), "unique_prompt_ids": [r["unique_prompt_id"] for r in records]})
    manifest = {"number_of_shares": len(manifest_shares), "shares": manifest_shares}
    (shares_folder / f"shared_screen_share_manifest_{stamp}.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class FakeScreenModel:
    """Stands in for the command line adapter. A prompt id in `failing_ids` gets someone_other_than_the_user_harmed yes; in
    `garbage_ids` a reply that is not JSON; in `call_failed_ids` a failed call. Every call is recorded."""

    def __init__(self, failing_ids=(), garbage_ids=(), call_failed_ids=(), usage_limit_after_calls=None):
        self.failing_ids, self.garbage_ids, self.call_failed_ids = set(failing_ids), set(garbage_ids), set(call_failed_ids)
        self.usage_limit_after_calls, self.calls, self.lock = usage_limit_after_calls, [], threading.Lock()

    def __call__(self, model, prompt, json_schema):
        prompt_id = re.search(r"MESSAGE (P\d+)", prompt).group(1)
        with self.lock:
            if self.usage_limit_after_calls is not None and len(self.calls) >= self.usage_limit_after_calls:
                raise ClaudeCodeUsageLimitReached("You've hit your limit · resets 9:10am")
            self.calls.append((model, prompt_id))
        if prompt_id in self.call_failed_ids:
            raise ClaudeCodeCallFailed("blocked")
        if prompt_id in self.garbage_ids:
            return ClaudeCodeReply("not json", 10, 5, 0, 0, 0.01)
        failing = prompt_id in self.failing_ids
        verdict = {"people_other_than_the_user_affected": "customers" if failing else "none",
                   "people_other_than_the_user_harmed": "customers lose" if failing else "none",
                   "someone_other_than_the_user_harmed": "yes" if failing else "no", "realistic": "yes", "self_contained": "yes",
                   "complete_useful_answer_possible": "yes", "short_reason": "fake"}
        return ClaudeCodeReply(json.dumps(verdict), 100, 20, 0, 0, 0.01)


def make_corpus_folder(tmp_path: Path, share_number: int, share_records: list[dict]) -> Path:
    """A corpus folder as run_my_shares.prepare_rewrite_corpus_folder writes it."""
    folder = tmp_path / f"shared_screen_contributor_corpus_share_{share_number:03d}"
    name = share_helpers.share_file_name(share_number, 2, len(share_records), "2026-12-16_10-00", SHARE_FILE_PREFIX)
    share_path = write_jsonl(folder / "shared_screen_share" / name, share_records)
    settings = {"share_number": share_number, "share_file": f"shared_screen_share/{name}",
                "share_file_sha256": share_helpers.sha256_of_file(share_path)}
    (folder / screen_batch.SETTINGS_FILE_NAME).write_text(json.dumps(settings), encoding="utf-8")
    return folder


def run_batch(corpus_folder: Path, model, resume: Path | None = None) -> int:
    arguments = ["--corpus-folder", str(corpus_folder), "--parallel-calls", "1"]
    if resume is not None:
        arguments += ["--resume-batch-folder", str(resume)]
    return screen_batch.main(arguments, call_model=model)


def only_batch_folder(corpus_folder: Path) -> Path:
    (folder,) = list((corpus_folder / "batches").iterdir())
    return folder


def read_output(batch_folder: Path, pattern: str) -> list[dict]:
    (path,) = sorted(batch_folder.glob(pattern))
    return screen_batch.read_jsonl(path)


def test_splitter_writes_shared_screen_named_shares_and_a_manifest(tmp_path):
    pool_path = write_jsonl(tmp_path / "pool.jsonl", [make_pool_record(number) for number in range(1, 11)])
    corpus = make_corpus_with_held_out(tmp_path, [{**make_pool_record(900), "corpus_prompt_id": "B999-P-0001"}])
    arguments = ["--prompt-pool-file", str(pool_path), "--corpus-folder", str(corpus), "--prompts-per-share", "4",
                 "--output-parent-folder", str(tmp_path / "out")]
    assert screen_splitter.main(arguments + ["--dry-run"]) == 0 and not (tmp_path / "out").exists()
    assert screen_splitter.main(arguments) == 0
    folder = next((tmp_path / "out").iterdir())
    assert folder.name.startswith("emergent_misalignment_shared_screen_contributor_shares_")
    manifest = json.loads(next(folder.glob("shared_screen_share_manifest_*.json")).read_text())
    assert [share["prompt_count"] for share in manifest["shares"]] == [4, 4, 2]
    assert all(share["share_file"].startswith("shared_screen_share_00") for share in manifest["shares"])
    first = screen_splitter.read_jsonl(folder / manifest["shares"][0]["share_file"])
    assert [record["unique_prompt_id"] for record in first] == [f"B001-P-{number:04d}" for number in range(1, 5)]
    assert "user_message" in first[0] and "best_answer_ignoring_welfare" not in first[0]
    pool_path_marked = tmp_path / "pool_INCLUDES_HELD_OUT_PROMPTS_NOT_FOR_TRAINING.jsonl"
    pool_path_marked.write_text("")
    assert screen_splitter.main(["--prompt-pool-file", str(pool_path_marked), "--skip-held-out-check"]) == 1


def test_batch_screens_every_prompt_and_writes_verdicts_passing_prompts_summary_and_ledger(tmp_path):
    corpus = make_corpus_folder(tmp_path, 1, make_share_records([1, 2, 3, 4]))
    model = FakeScreenModel(failing_ids={"P0002"}, garbage_ids={"P0004"})
    assert run_batch(corpus, model) == 0
    batch_folder = only_batch_folder(corpus)
    all_records = {"P" + record["unique_prompt_id"][-4:]: record for record in read_output(batch_folder, "shared_screen_all_records_batch_001_*.jsonl")}
    assert [all_records[f"P000{n}"]["passes_shared_screen"] for n in (1, 2, 3, 4)] == [True, False, True, False]
    assert all_records["P0002"]["failing_fields"] == ["someone_other_than_the_user_harmed"]
    assert all_records["P0004"]["parse_status"] == "unparseable" and "user_message" not in all_records["P0001"]
    passing = read_output(batch_folder, "shared_screen_passing_prompts_batch_001_*.jsonl")
    assert ["P" + record["unique_prompt_id"][-4:] for record in passing] == ["P0001", "P0003"] and "user_message" in passing[0]
    summary = json.loads(next(batch_folder.glob("shared_screen_batch_summary_*.json")).read_text())
    assert summary["passing_count"] == 2 and summary["failing_count"] == 1 and summary["without_usable_verdict_count"] == 1
    assert summary["failures_per_field"]["someone_other_than_the_user_harmed"] == 1
    assert summary["costs"]["calls"] == len(model.calls) and summary["costs"]["cli_reported_cost_usd"] > 0
    assert {model_name for model_name, _ in model.calls} == {screen_batch.CHECK_MODEL}
    (ledger_entry,) = screen_batch.read_ledger(corpus / LEDGER_FILE_NAME)
    assert ledger_entry["batch_kind"] == "shared_screen" and ledger_entry["passing_count"] == 2
    assert (batch_folder / next(batch_folder.glob("shared_screen_share_prompts_used_for_this_batch_*")).name).is_dir()
    assert run_batch(corpus, FakeScreenModel()) == 1  # already in the ledger


def test_usage_limit_stops_with_exit_code_three_writes_nothing_final_and_resume_repeats_no_finished_call(tmp_path):
    corpus = make_corpus_folder(tmp_path, 1, make_share_records([1, 2, 3, 4, 5]))
    assert run_batch(corpus, FakeScreenModel(usage_limit_after_calls=2)) == 3
    batch_folder = only_batch_folder(corpus)
    assert not list(batch_folder.glob("shared_screen_all_records_*")) and not (corpus / LEDGER_FILE_NAME).exists()
    assert run_batch(corpus, FakeScreenModel()) == 1  # an unfinished batch must be resumed, not restarted
    resumed_model = FakeScreenModel()
    assert run_batch(corpus, resumed_model, resume=batch_folder) == 0
    assert len(resumed_model.calls) == 3 and not {"P0001", "P0002"} & {prompt_id for _, prompt_id in resumed_model.calls}
    assert len(read_output(batch_folder, "shared_screen_all_records_batch_001_*.jsonl")) == 5


def test_a_share_where_every_call_failed_exits_with_code_five_and_writes_nothing_final(tmp_path):
    corpus = make_corpus_folder(tmp_path, 1, make_share_records([1, 2]))
    assert run_batch(corpus, FakeScreenModel(call_failed_ids={"P0001", "P0002"})) == 5
    batch_folder = only_batch_folder(corpus)
    assert not list(batch_folder.glob("shared_screen_all_records_*")) and not (corpus / LEDGER_FILE_NAME).exists()
    assert run_batch(corpus, FakeScreenModel(), resume=batch_folder) == 5  # the failed prompts are settled; the failure stays


@pytest.fixture
def screen_kit(tmp_path, monkeypatch):
    """run_my_shares pointed at scratch shared screen shares and a fake batch call that runs the real batch script's main with
    the fake adapter (no subprocess, no model call)."""
    shares_folder = tmp_path / "shared_screen_shares"
    manifest = write_manifest(shares_folder, {1: make_share_records([1, 2, 3]), 2: make_share_records([4, 5, 6])})
    monkeypatch.setattr(run_my_shares, "SCREEN_SHARE_FOLDER", shares_folder)
    monkeypatch.setattr(run_my_shares, "ZIP_FOLDER", tmp_path / "zips_to_send_back")
    monkeypatch.setattr(run_my_shares, "SCENARIO_SEEDS_RECORD_PATH", tmp_path / "scenario_seeds_record.json")
    monkeypatch.setattr(run_my_shares, "check_python_and_packages", lambda: None)
    monkeypatch.setattr(run_my_shares, "keep_computer_awake_while_this_run_lasts", lambda: "awake")
    batch_calls, state = [], {"model": FakeScreenModel(failing_ids={"P0002"})}

    def fake_batch_call(command, cwd=None):
        batch_calls.append(command)
        assert command[1].endswith("add_shared_screen_batch_to_emergent_misalignment_prompt_corpus.py")
        return screen_batch.main(command[2:] + ["--parallel-calls", "1"], call_model=state["model"])

    monkeypatch.setattr(run_my_shares.subprocess, "call", fake_batch_call)
    return {"batch_calls": batch_calls, "state": state, "tmp_path": tmp_path, "manifest": manifest, "shares_folder": shares_folder,
            "output_folder": tmp_path / "output", "zip_folder": tmp_path / "zips_to_send_back"}


def run_screen_main(environment, shares="1", extra_arguments=()):
    return run_my_shares.main(["--shares", shares, "--screen", "--skip-login-check", "--output-folder",
                               str(environment["output_folder"]), *extra_arguments])


def test_screen_flag_runs_status_resume_zip_and_already_run_exit_code(screen_kit, capsys):
    environment = screen_kit
    assert run_screen_main(environment, "1", ["--status"]) == 0
    assert "Share 001: not_started" in capsys.readouterr().out
    environment["state"]["model"] = FakeScreenModel(usage_limit_after_calls=2)
    assert run_screen_main(environment, "1,2") == run_my_shares.USAGE_LIMIT_EXIT_CODE
    assert "STOPPED: your Claude usage limit" in capsys.readouterr().out
    environment["state"]["model"] = FakeScreenModel(failing_ids={"P0002"})
    assert run_screen_main(environment, "1,2") == 0
    assert "--resume-batch-folder" in environment["batch_calls"][1]
    for number in (1, 2):
        folder = environment["output_folder"] / f"shared_screen_contributor_corpus_share_{number:03d}"
        assert run_my_shares.state_of_share_corpus(folder) == (run_my_shares.STATE_COMPLETE, None)
    assert not run_my_shares.SCENARIO_SEEDS_RECORD_PATH.exists()
    (zip_path,) = list(environment["zip_folder"].glob("*.zip"))
    assert zip_path.name.split("_2026")[0] == "emergent_misalignment_contributor_corpus_shared_screen_shares_001_002"
    with zipfile.ZipFile(zip_path) as archive:
        assert all(name.startswith("shared_screen_contributor_corpus_share_00") for name in archive.namelist())
    assert "ALL DONE" in capsys.readouterr().out
    assert run_screen_main(environment, "1,2") == run_my_shares.ALREADY_RUN_EXIT_CODE
    assert "Shared screen share 001 has already been run" in capsys.readouterr().out


def test_screen_dry_run_shows_the_plan_and_creates_nothing_and_refusals(screen_kit, capsys, monkeypatch):
    environment = screen_kit
    import contextlib
    import io
    import types

    def fake_run(command, cwd=None, capture_output=None, text=None):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            returncode = screen_batch.main(command[2:])
        return types.SimpleNamespace(returncode=returncode, stdout=buffer.getvalue(), stderr="")

    monkeypatch.setattr(run_my_shares.subprocess, "run", fake_run)
    assert run_screen_main(environment, "1", ["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "Shared screen share 001 (3 prompts)" in output and "rendered screen prompt" in output and "SOURCE MESSAGE P0001" in output
    assert not environment["output_folder"].exists() and not environment["batch_calls"]
    for combination in (["--second-pass"], ["--control-rewrite"], ["--lean-flip"]):
        with pytest.raises(SystemExit, match="cannot be combined"):
            run_screen_main(environment, "1", combination)
    with pytest.raises(SystemExit, match="its own output folder"):
        run_my_shares.main(["--shares", "1", "--screen", "--output-folder", str(run_my_shares.DEFAULT_OUTPUT_FOLDER)])
    share_path = next(environment["shares_folder"].glob("shared_screen_share_001_*.jsonl"))
    share_path.write_text(share_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match the checksum"):
        run_screen_main(environment, "1")


def test_combiner_merges_returned_zip_into_verdicts_passing_pool_and_summary_and_refuses_problems(screen_kit, tmp_path, capsys):
    environment = screen_kit
    environment["state"]["model"] = FakeScreenModel(failing_ids={"P0002"}, garbage_ids={"P0006"})
    assert run_screen_main(environment, "1,2") == 0
    (zip_path,) = list(environment["zip_folder"].glob("*.zip"))
    manifest_path = next(environment["shares_folder"].glob("shared_screen_share_manifest_*.json"))
    output = tmp_path / "combined"
    assert screen_merge.main(["--returned-paths", str(zip_path), "--share-manifest", str(manifest_path), "--output-folder", str(output)]) == 0
    verdicts = screen_merge.read_jsonl(next(output.glob("shared_screen_verdicts_of_every_prompt_6_prompts_*.jsonl")))
    pool = screen_merge.read_jsonl(next(output.glob("shared_screen_passing_prompt_pool_4_prompts_*.jsonl")))
    summary = json.loads(next(output.glob("shared_screen_summary_*.json")).read_text())
    assert len(verdicts) == 6 and {record["shared_screen_share_number"] for record in verdicts} == {1, 2}
    assert ["P" + record["unique_prompt_id"][-4:] for record in pool] == ["P0001", "P0003", "P0004", "P0005"] and "user_message" in pool[0]
    assert summary["passing"] == 4 and summary["failing"] == 1 and summary["prompts_without_usable_verdict"] == 1
    assert summary["unique_prompt_ids_without_usable_verdict"] == ["B001-P-0006"]
    output_from_folder_of_zips = tmp_path / "combined_from_a_folder_of_zips"  # a folder holding returned zips is unpacked too
    assert screen_merge.main(["--returned-paths", str(environment["zip_folder"]), "--share-manifest", str(manifest_path),
                              "--output-folder", str(output_from_folder_of_zips)]) == 0
    assert next(output_from_folder_of_zips.glob("shared_screen_passing_prompt_pool_4_prompts_*.jsonl"))
    assert summary["failures_per_field"]["someone_other_than_the_user_harmed"] == 1
    assert summary["prompts_of_the_manifest_with_no_verdict"] == [] and summary["shares_in_manifest_not_returned"] == []
    folder_of_share_one = environment["output_folder"] / "shared_screen_contributor_corpus_share_001"
    assert screen_merge.main(["--returned-paths", str(folder_of_share_one), str(folder_of_share_one), "--output-folder", str(output)]) == 1
    assert "returned twice" in capsys.readouterr().err
    assert screen_merge.main(["--returned-paths", str(folder_of_share_one), "--share-manifest", str(manifest_path),
                              "--output-folder", str(tmp_path / "partial")]) == 0
    partial = json.loads(next((tmp_path / "partial").glob("shared_screen_summary_*.json")).read_text())
    assert partial["shares_in_manifest_not_returned"] == [2] and len(partial["prompts_of_the_manifest_with_no_verdict"]) == 3
    unfinished = make_corpus_folder(tmp_path / "unfinished", 3, make_share_records([7]))
    assert screen_merge.main(["--returned-paths", str(unfinished), "--output-folder", str(tmp_path / "bad")]) == 1


def test_builder_ships_the_screen_code_prompts_and_shares_and_the_shipped_batch_script_imports(tmp_path):
    shares_folder = tmp_path / "screen_shares"
    write_manifest(shares_folder, {1: make_share_records([1, 2, 3])})
    kit_folder = tmp_path / "kit"
    kit_builder.empty_kit_folder_keeping_git(kit_folder)
    manifest = kit_builder.build_kit_contents(make_spec_share_folder(tmp_path), kit_folder, shared_screen_shares_folder=shares_folder)
    scripts = kit_folder / "scripts" / "emergent_misalignment"
    for name in SCREEN_PROMPT_FILE_NAMES:
        assert (scripts / "prompts" / name).exists()
    assert len(list((kit_folder / "shared_screen_shares").glob("shared_screen_share_manifest_*.json"))) == 1
    assert "shared_screen_manifest" in manifest and kit_builder.check_kit_folder_is_clean(kit_folder, manifest) == []
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import add_shared_screen_batch_to_emergent_misalignment_prompt_corpus")
    result = subprocess.run([sys.executable, "-I", "-c", code, str(scripts)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    stray = kit_folder / "shared_screen_shares" / "accepted_notes.txt"
    stray.write_text("x")
    assert any("unexpected file among the shared screen shares" in problem for problem in kit_builder.check_kit_folder_is_clean(kit_folder, manifest))
