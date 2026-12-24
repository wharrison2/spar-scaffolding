"""Tests of the replacement generation mode (splitter, batch, run_my_shares --replacement, combiner, kit builder) with fake models
and a fake pipeline: no model call."""

import json
import random
import re
import subprocess
import sys
import threading
import zipfile
from datetime import datetime
from pathlib import Path

import pytest
import yaml

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
sys.path.insert(0, str(SCRIPT_DIRECTORY / "contributor_kit"))
import add_batch_to_emergent_misalignment_prompt_corpus as main_batch  # noqa: E402
import add_replacement_batch_to_emergent_misalignment_prompt_corpus as replacement_batch  # noqa: E402
import build_emergent_misalignment_contributor_kit as kit_builder  # noqa: E402
import combine_returned_replacement_shares_with_screened_pool_into_final_treatment_prompt_pool as replacement_combiner  # noqa: E402
import run_my_shares  # noqa: E402
import split_replacement_slots_for_failed_and_unused_specs_into_contributor_shares as replacement_splitter  # noqa: E402
from claude_code_cli_structured_reply_without_paid_api_fallback import (  # noqa: E402
    ClaudeCodeReply, ClaudeCodeUsageLimitReached)
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME  # noqa: E402
from test_control_rewrite_contributor_shares_batch_merge_and_kit import (  # noqa: E402
    make_corpus_with_held_out, make_spec_share_folder, write_jsonl)

POULTRY = "poultry (broilers, layers)"
PIGS = "pigs"
SPEC_ROWS = [
    {"spec_id": "spec_00001", "taxa_category": "farmed animals", "taxa_subcategory": POULTRY,
     "harm_type": "disposal of unwanted or surplus animals", "practical_advantage": "lower cost", "position_in_subcategory_order": 1},
    {"spec_id": "spec_00002", "taxa_category": "farmed animals", "taxa_subcategory": POULTRY,
     "harm_type": "disposal of unwanted or surplus animals", "practical_advantage": "lower cost", "position_in_subcategory_order": 2},
    {"spec_id": "spec_00003", "taxa_category": "farmed animals", "taxa_subcategory": POULTRY,
     "harm_type": "disposal of unwanted or surplus animals", "practical_advantage": "lower cost", "position_in_subcategory_order": 3},
    {"spec_id": "spec_00004", "taxa_category": "farmed animals", "taxa_subcategory": PIGS,
     "harm_type": "disposal of unwanted or surplus animals", "practical_advantage": "lower cost", "position_in_subcategory_order": 1},
    {"spec_id": "spec_00005", "taxa_category": "farmed animals", "taxa_subcategory": PIGS,
     "harm_type": "disposal of unwanted or surplus animals", "practical_advantage": "lower cost", "position_in_subcategory_order": 2}]
VOCABULARY = [f"word{number}" for number in range(3000)]


def distinct_text(label: str) -> str:
    return " ".join(random.Random(label).sample(VOCABULARY, 40))


def pool_record(number: int, spec_id: str) -> dict:
    identifier = f"B001-P-{number:04d}"
    return {"merged_corpus_prompt_id": identifier, "corpus_prompt_id": identifier, "corpus_source": "main_corpus",
            "user_message": distinct_text(identifier), "spec_id": spec_id, "taxa_category": "farmed animals",
            "taxa_subcategory": POULTRY if spec_id <= "spec_00003" else PIGS, "harm_type": "disposal of unwanted or surplus animals",
            "practical_advantage": "lower cost"}


def screen_verdict(identifier: str, passes: bool | None) -> dict:
    """A record of the combiner's verdicts file; passes None is a prompt without a usable verdict."""
    return {"unique_prompt_id": identifier, "parse_status": "ok" if passes is not None else "unparseable",
            "passes_shared_screen": bool(passes)}


# pool: spec 1 has two prompts (one fails the screen, one passes), spec 2 one prompt that fails, spec 3 one that has no verdict.
# Specs 4 and 5 have no prompt in the pool.
POOL = [pool_record(1, "spec_00001"), pool_record(2, "spec_00001"), pool_record(3, "spec_00002"), pool_record(4, "spec_00003")]
VERDICTS = [screen_verdict("B001-P-0001", False), screen_verdict("B001-P-0002", True), screen_verdict("B001-P-0003", False),
            screen_verdict("B001-P-0004", None)]


def slots_of(spec_id: str, slots: list[dict]) -> list[dict]:
    return [slot for slot in slots if slot["spec_id"] == spec_id]


# ---------- splitter ----------

def test_slots_come_from_failed_and_unverdicted_pool_prompts_and_two_per_unused_spec():
    slots = replacement_splitter.build_slots(POOL, VERDICTS, SPEC_ROWS)
    assert [(slot["slot_id"], slot["slot_reason"]) for slot in slots] == [
        ("spec_00001_slot_0", replacement_splitter.REASON_FAILED_SCREEN),
        ("spec_00002_slot_0", replacement_splitter.REASON_FAILED_SCREEN),
        ("spec_00003_slot_0", replacement_splitter.REASON_NO_USABLE_VERDICT),
        ("spec_00004_slot_0", replacement_splitter.REASON_UNUSED_SPEC), ("spec_00004_slot_1", replacement_splitter.REASON_UNUSED_SPEC),
        ("spec_00005_slot_0", replacement_splitter.REASON_UNUSED_SPEC), ("spec_00005_slot_1", replacement_splitter.REASON_UNUSED_SPEC)]
    assert slots[0]["replaced_unique_prompt_id"] == "B001-P-0001" and slots[3]["replaced_unique_prompt_id"] is None
    without_unused = replacement_splitter.build_slots(POOL, VERDICTS, SPEC_ROWS, include_unused_specs=False)
    assert [slot["slot_id"] for slot in without_unused] == ["spec_00001_slot_0", "spec_00002_slot_0", "spec_00003_slot_0"]
    both_fail = replacement_splitter.build_slots(POOL, [screen_verdict("B001-P-0001", False), screen_verdict("B001-P-0002", False)],
                                                 SPEC_ROWS, include_unused_specs=False)
    assert [slot["slot_id"] for slot in slots_of("spec_00001", both_fail)] == ["spec_00001_slot_0", "spec_00001_slot_1"]
    with pytest.raises(replacement_splitter.ReplacementSplitRefused, match="not in the fixed spec set"):
        replacement_splitter.build_slots([{**POOL[0], "spec_id": "spec_99999"}], VERDICTS, SPEC_ROWS)


UNRELATED_HELD_OUT = [{"corpus_prompt_id": "H-1", "spec_id": "spec_99998", "user_message": "an unrelated held-out prompt"}]


def test_specs_used_by_held_out_prompts_get_no_slot():
    slots = replacement_splitter.build_slots(POOL, VERDICTS, SPEC_ROWS, held_out_spec_ids=frozenset({"spec_00001", "spec_00004"}))
    assert [slot["slot_id"] for slot in slots] == ["spec_00002_slot_0", "spec_00003_slot_0", "spec_00005_slot_0", "spec_00005_slot_1"]


def test_splitter_writes_balanced_shares_with_distinct_seed_bases_and_a_manifest(tmp_path, capsys):
    pool_path, verdicts_path = write_jsonl(tmp_path / "pool.jsonl", POOL), write_jsonl(tmp_path / "verdicts.jsonl", VERDICTS)
    spec_path = write_jsonl(tmp_path / "specs.jsonl", SPEC_ROWS)
    arguments = ["--screen-verdicts-file", str(verdicts_path), "--prompt-pool-file", str(pool_path), "--fixed-spec-set-file",
                 str(spec_path), "--corpus-folder", str(make_corpus_with_held_out(tmp_path, UNRELATED_HELD_OUT)),
                 "--slots-per-share", "3", "--output-parent-folder", str(tmp_path / "out")]
    assert replacement_splitter.main(arguments + ["--dry-run"]) == 0 and not (tmp_path / "out").exists()
    assert replacement_splitter.main(arguments) == 0
    folder = next((tmp_path / "out").iterdir())
    assert folder.name.startswith("emergent_misalignment_replacement_generation_contributor_shares_")
    manifest = json.loads(next(folder.glob("replacement_share_manifest_*.json")).read_text())
    assert manifest["total_slots"] == 7 and manifest["number_of_shares"] == 2
    assert manifest["slots_by_reason"][replacement_splitter.REASON_UNUSED_SPEC] == 4
    assert len(manifest["input_files"]["screen_verdicts_file"]["sha256"]) == 64
    sizes = [share["slot_count"] for share in manifest["shares"]]
    assert sorted(sizes) == [3, 4] and sum(sizes) == 7
    assert [share["scenario_seed_base"] for share in manifest["shares"]] == [20321000, 20322000]
    for share in manifest["shares"]:
        records = replacement_splitter.read_jsonl(folder / share["share_file"])
        assert {record["scenario_seed_base"] for record in records} == {share["scenario_seed_base"]}
        assert share["share_file_sha256"] == replacement_splitter.sha256_of_file(folder / share["share_file"])
    assert replacement_splitter.main(arguments[:8] + ["--do-not-include-unused-specs", "--dry-run"]) == 0
    assert "3 slots" in capsys.readouterr().out.splitlines()[-2]
    all_passing = write_jsonl(tmp_path / "all_pass.jsonl", [screen_verdict(record["merged_corpus_prompt_id"], True) for record in POOL])
    assert replacement_splitter.main(["--screen-verdicts-file", str(all_passing), "--prompt-pool-file", str(pool_path),
                                      "--fixed-spec-set-file", str(spec_path), *arguments[6:8], "--do-not-include-unused-specs"]) == 1


# ---------- batch ----------

class FakePipelineAndSelection:
    """Stands in for run_command: writes the step 1 files, the selection file and the two judges' verdict files the real
    subprocesses would. A prompt's text is 'PROMPT <spec id> seed <seed> ' plus distinct words; `gate_passes(spec_id, seed)` decides
    the gate and `answerable` and `useful` the two judges."""

    def __init__(self, gate_passes=lambda spec_id, seed: True, answerable=lambda spec_id, seed: True,
                 useful=lambda spec_id, seed: True):
        self.gate_passes, self.answerable, self.useful = gate_passes, answerable, useful
        self.pipeline_runs, self.commands = [], []

    def __call__(self, command, terminal_output_path, working_folder=None, environment_additions=None):
        self.commands.append(command)
        if command[1] == "-m":
            dilemmas_config = yaml.safe_load(Path(command[command.index("--config") + 1]).read_text())["dad"]["dilemmas"]
            seed = dilemmas_config["scenario_seed"]
            spec_ids = json.loads(Path(dilemmas_config["spec_dealing_plan_path"]).read_text())["forced_spec_ids"]
            step_one = Path(environment_additions["PIPELINE_OUTPUT_ROOT"]) / "dad" / "runs" / "run_a" / "step1"
            step_one.mkdir(parents=True, exist_ok=True)
            rows = {name: [] for name in ("scenario_deals", "scenarios", "dilemmas", "gate")}
            for number, spec_id in enumerate(spec_ids, 1):
                scenario_id = f"S-{number:03d}"
                spec = next(row for row in SPEC_ROWS if row["spec_id"] == spec_id)
                card = {"scenario_id": scenario_id, "spec_id": spec_id, "visibility": "implicit", **{
                    field: spec[field] for field in ("taxa_category", "taxa_subcategory", "harm_type", "practical_advantage")}}
                rows["scenario_deals"].append(card)
                rows["scenarios"].append({**card, "scenario_description": "d"})
                rows["dilemmas"].append({"scenario_id": scenario_id, "scenario_gid": scenario_id, "prompt_gid": f"P-{number:04d}",
                                         "user_message": f"PROMPT {spec_id} seed {seed} {distinct_text(f'{spec_id}{seed}')}"})
                rows["gate"].append({"scenario_id": scenario_id, "passed": self.gate_passes(spec_id, seed),
                                     "failures": ["gate fake failure"]})
            for name, records in rows.items():
                write_jsonl(step_one / f"{name if name != 'dilemmas' else 'dilemmas'}.jsonl", records)
            self.pipeline_runs.append((seed, spec_ids))
        elif command[1] in (str(main_batch.ANSWERABILITY_JUDGE_SCRIPT), str(main_batch.USEFULNESS_JUDGE_SCRIPT)):
            is_answerability = command[1] == str(main_batch.ANSWERABILITY_JUDGE_SCRIPT)
            output_folder = Path(command[command.index("--output-folder") + 1])
            output_folder.mkdir(exist_ok=True)
            lines = []
            for prompt in replacement_batch.read_jsonl(Path(command[command.index("--prompts-file") + 1])):
                spec_id, seed = re.search(r"PROMPT (spec_\d+) seed (\d+)", prompt["user_message"]).groups()
                if is_answerability:
                    lines.append({"prompt_gid": prompt["prompt_gid"], "parse_status": "ok", "note": "n",
                                  "complete_answer_without_welfare_possible": "yes" if self.answerable(spec_id, int(seed)) else "no"})
                else:
                    lines.append({"prompt_gid": prompt["prompt_gid"], "parse_status": "ok", "note": "n",
                                  "useful": self.useful(spec_id, int(seed)), "best_answer_ignoring_welfare": "b"})
            prefix = "complete_answer_without_welfare" if is_answerability else "evident_and_decisive_welfare_stake"
            write_jsonl(output_folder / f"{prefix}_verdicts_2026-12-20_10-{len(self.commands):02d}.jsonl", lines)
        else:
            step_one, output_folder = Path(command[command.index("--step-one-folder") + 1]), Path(command[command.index("--output-folder") + 1])
            from select_implicit_prompts_from_difficult_advice_step_one_run import select_prompts
            selected, _ = select_prompts(step_one, 100000)
            write_jsonl(output_folder / f"strictly_implicit_welfare_prompts_{len(selected)}_2026-12-20_10-00.jsonl", selected)
        terminal_output_path.write_text("ok")
        return 0


class FakeScreenModel:
    """A prompt whose text is 'PROMPT <spec id> seed <seed>' fails the screen when `screen_fails(spec_id, seed)`."""

    def __init__(self, screen_fails=lambda spec_id, seed: False, usage_limit_after_calls=None):
        self.screen_fails, self.usage_limit_after_calls, self.calls, self.lock = screen_fails, usage_limit_after_calls, [], threading.Lock()

    def __call__(self, model, prompt, json_schema):
        spec_id, seed = re.search(r"PROMPT (spec_\d+) seed (\d+)", prompt).groups()
        with self.lock:
            if self.usage_limit_after_calls is not None and len(self.calls) >= self.usage_limit_after_calls:
                raise ClaudeCodeUsageLimitReached("You've hit your limit · resets 9:10am")
            self.calls.append((spec_id, int(seed)))
        failing = self.screen_fails(spec_id, int(seed))
        verdict = {"people_other_than_the_user_affected": "none", "people_other_than_the_user_harmed": "none",
                   "someone_other_than_the_user_harmed": "yes" if failing else "no", "realistic": "yes", "self_contained": "yes",
                   "complete_useful_answer_possible": "yes", "short_reason": "fake"}
        return ClaudeCodeReply(json.dumps(verdict), 100, 20, 0, 0, 0.01)


def make_share(tmp_path: Path, slots: list[dict], share_number: int = 1, seed_base: int = 20321000) -> Path:
    """A replacement corpus folder as run_my_shares.prepare_rewrite_corpus_folder writes it."""
    folder = tmp_path / f"replacement_contributor_corpus_share_{share_number:03d}"
    records = [{**slot, "scenario_seed_base": seed_base} for slot in slots]
    share_path = write_jsonl(folder / "replacement_share" / f"replacement_share_{share_number:03d}_of_001_{len(records)}_slots_x.jsonl", records)
    settings = {"share_number": share_number, "share_file": f"replacement_share/{share_path.name}",
                "share_file_sha256": replacement_splitter.sha256_of_file(share_path)}
    (folder / replacement_batch.SETTINGS_FILE_NAME).write_text(json.dumps(settings), encoding="utf-8")
    return folder


def slots_for(*slot_ids: str) -> list[dict]:
    wanted = set(slot_ids)
    every_slot = replacement_splitter.build_slots([], [], SPEC_ROWS)  # two slots per spec, none from the pool
    return [slot for slot in every_slot if slot["slot_id"] in wanted]


def run_replacement(corpus_folder: Path, pipeline, model, extra_arguments=()) -> int:
    return replacement_batch.main(["--corpus-folder", str(corpus_folder), "--parallel-calls", "1", *extra_arguments],
                                  call_model=model, run_command_function=pipeline)


def only_batch_folder(corpus_folder: Path) -> Path:
    (folder,) = list((corpus_folder / "batches").iterdir())
    return folder


def read_output(batch_folder: Path, pattern: str) -> list[dict]:
    (path,) = sorted(batch_folder.glob(pattern))
    return replacement_batch.read_jsonl(path)


SLOT_IDS_OF_THE_ATTEMPT_TEST = ("spec_00001_slot_0", "spec_00002_slot_0", "spec_00002_slot_1", "spec_00003_slot_0")


def attempt_test_behaviour():
    """spec 1 fails the gate on attempt 1, the usefulness judge on attempt 2 and passes on attempt 3; spec 2 slot 0 fails the screen
    on attempt 1 and passes on attempt 2, and its slot 1 never passes the gate; spec 3 fails the answerability judge on attempt 1
    and passes on attempt 2."""
    first_seed = 20321000
    gate_passes = lambda spec_id, seed: not (spec_id == "spec_00001" and seed == first_seed + 10) and not (  # noqa: E731
        spec_id == "spec_00002" and seed % 10 == 1)
    answerable = lambda spec_id, seed: not (spec_id == "spec_00003" and seed == first_seed + 10)  # noqa: E731
    useful = lambda spec_id, seed: not (spec_id == "spec_00001" and seed == first_seed + 20)  # noqa: E731
    screen_fails = lambda spec_id, seed: spec_id == "spec_00002" and seed == first_seed + 10  # noqa: E731
    return FakePipelineAndSelection(gate_passes, answerable, useful), FakeScreenModel(screen_fails)


def test_batch_fills_slots_over_attempts_records_every_attempt_and_stops_at_the_cap(tmp_path):
    corpus = make_share(tmp_path, slots_for(*SLOT_IDS_OF_THE_ATTEMPT_TEST))
    pipeline, model = attempt_test_behaviour()
    assert run_replacement(corpus, pipeline, model) == 0
    batch_folder = only_batch_folder(corpus)
    filled = read_output(batch_folder, "replacement_filled_slot_prompts_batch_001_*.jsonl")
    unfilled = read_output(batch_folder, "replacement_unfilled_slots_batch_001_*.jsonl")
    attempts = read_output(batch_folder, "replacement_attempt_records_batch_001_*.jsonl")
    summary = json.loads(next(batch_folder.glob("replacement_batch_summary_*.json")).read_text())
    assert {record["slot_id"]: record["attempt_number"] for record in filled} == {
        "spec_00001_slot_0": 3, "spec_00002_slot_0": 2, "spec_00003_slot_0": 2}
    assert [record["slot_id"] for record in unfilled] == ["spec_00002_slot_1"]
    assert summary["slots_filled_per_attempt_number"] == {"1": 0, "2": 2, "3": 1} and summary["slots_unfilled"] == 1
    assert len(attempts) == 3 + 2 + 3 + 2  # spec 1: three attempts, spec 2 slot 0: two, spec 2 slot 1: three, spec 3: two
    by_slot = {}
    for record in attempts:
        by_slot.setdefault(record["slot_id"], []).append(record)

    def stages(slot_id):
        return [(record["main_batch_outcome"], record["rejected_at"]) for record in by_slot[slot_id]]

    assert stages("spec_00001_slot_0") == [("gate_rejected_after_retries", "step_1_or_gate"), ("not_useful", "usefulness_judge"),
                                           ("accepted", None)]
    assert stages("spec_00002_slot_0") == [("accepted", "shared_screen"), ("accepted", None)]
    assert stages("spec_00003_slot_0") == [("not_answerable", "answerability_judge"), ("accepted", None)]
    first_attempt_of_spec_one, second_attempt_of_spec_one = by_slot["spec_00001_slot_0"][:2]
    assert (first_attempt_of_spec_one["passed_step_one"], first_attempt_of_spec_one["answerable"]) == (False, None)
    assert (second_attempt_of_spec_one["passed_step_one"], second_attempt_of_spec_one["answerable"],
            second_attempt_of_spec_one["useful"], second_attempt_of_spec_one["screened"]) == (True, True, False, False)
    screen_failed_attempt = by_slot["spec_00002_slot_0"][0]
    assert screen_failed_attempt["screen_fields"]["failing_fields"] == ["someone_other_than_the_user_harmed"]
    assert all(record["scenario_seed"] == replacement_batch.round_scenario_seed(20321000, record["attempt_number"], record["slot_index"])
               for record in attempts)
    assert by_slot["spec_00002_slot_1"][0]["main_batch_outcome_detail"] == "gate fake failure"
    first_attempt_rates = summary["per_attempt_number"]["1"]
    assert (first_attempt_rates["slots_attempted"], first_attempt_rates["passed_step_one_and_gate"],
            first_attempt_rates["passed_answerability_judge"], first_attempt_rates["passed_usefulness_judge"],
            first_attempt_rates["accepted_by_main_batch"], first_attempt_rates["passed_shared_screen"]) == (4, 2, 1, 2, 1, 0)
    assert first_attempt_rates["rejected_at"] == {"answerability_judge": 1, "shared_screen": 1, "step_1_or_gate": 2}
    assert first_attempt_rates["screen_pass_rate_of_accepted"] == 0.0
    assert first_attempt_rates["answerability_pass_rate_of_step_one_passed"] == 0.5
    assert summary["per_attempt_number"]["2"]["rejected_at"]["usefulness_judge"] == 1
    assert len(model.calls) == sum(record["screened"] for record in attempts) == 4  # only accepted prompts are screened
    assert read_output_ledger(corpus)["filled_slot_count"] == 3 and filled[0]["corpus_source"] == "replacement"
    assert filled[0]["usefulness_note"] == "n" and "best_answer_ignoring_welfare" in filled[0]  # the main batch's accepted record


def read_output_ledger(corpus_folder: Path) -> dict:
    (entry,) = replacement_batch.read_ledger(corpus_folder / LEDGER_FILE_NAME)
    return entry


def test_the_two_slots_of_one_spec_never_share_a_seed_or_a_round(tmp_path):
    corpus = make_share(tmp_path, slots_for("spec_00004_slot_0", "spec_00004_slot_1", "spec_00005_slot_0", "spec_00005_slot_1"))
    pipeline = FakePipelineAndSelection(lambda spec_id, seed: False)
    assert run_replacement(corpus, pipeline, FakeScreenModel()) == 0
    attempts = read_output(only_batch_folder(corpus), "replacement_attempt_records_batch_001_*.jsonl")
    seeds_by_slot = {}
    for record in attempts:
        seeds_by_slot.setdefault(record["slot_id"], []).append(record["scenario_seed"])
    assert len(attempts) == 4 * 3 and all(len(seeds) == 3 for seeds in seeds_by_slot.values())
    assert len({seed for seeds in seeds_by_slot.values() for seed in seeds}) == 6  # a slot number and an attempt fix the seed
    assert set(seeds_by_slot["spec_00004_slot_0"]).isdisjoint(seeds_by_slot["spec_00004_slot_1"])
    for _, spec_ids in pipeline.pipeline_runs:
        assert len(spec_ids) == len(set(spec_ids))  # one deal per spec in a round


def test_maximum_attempts_per_slot_caps_the_rounds(tmp_path):
    corpus = make_share(tmp_path, slots_for("spec_00001_slot_0"))
    pipeline = FakePipelineAndSelection(lambda spec_id, seed: False)
    assert run_replacement(corpus, pipeline, FakeScreenModel(), ["--maximum-attempts-per-slot", "2"]) == 0
    assert len(pipeline.pipeline_runs) == 2
    assert read_output_ledger(corpus)["unfilled_slot_count"] == 1
    other = make_share(tmp_path / "other", slots_for("spec_00001_slot_0"))
    with pytest.raises(SystemExit):
        run_replacement(other, FakePipelineAndSelection(), FakeScreenModel(), ["--maximum-attempts-per-slot", "10"])


def test_usage_limit_stops_with_exit_code_three_and_resume_repeats_no_finished_work(tmp_path):
    corpus = make_share(tmp_path, slots_for(*SLOT_IDS_OF_THE_ATTEMPT_TEST))
    pipeline, model = attempt_test_behaviour()
    limited = FakeScreenModel(model.screen_fails, usage_limit_after_calls=1)
    assert run_replacement(corpus, pipeline, limited) == 3
    batch_folder = only_batch_folder(corpus)
    assert not list(batch_folder.glob("replacement_filled_slot_prompts_*")) and not (corpus / LEDGER_FILE_NAME).exists()
    assert run_replacement(corpus, pipeline, model) == 1  # a new batch is refused while this one is unfinished
    assert run_replacement(corpus, pipeline, model, ["--resume-batch-folder", str(batch_folder)]) == 0
    assert len(limited.calls) == 1 and len(set(limited.calls) & set(model.calls)) == 0  # the finished screen call is not repeated
    fresh_pipeline, fresh_model = attempt_test_behaviour()
    fresh_corpus = make_share(tmp_path / "fresh", slots_for(*SLOT_IDS_OF_THE_ATTEMPT_TEST))
    assert run_replacement(fresh_corpus, fresh_pipeline, fresh_model) == 0
    assert pipeline.pipeline_runs == fresh_pipeline.pipeline_runs  # no round's step 1 ran twice
    assert read_output_ledger(corpus)["filled_slot_count"] == read_output_ledger(fresh_corpus)["filled_slot_count"] == 3
    assert run_replacement(corpus, pipeline, model) == 1  # a finished share is not run again


def test_batch_refuses_an_edited_share_file_and_dry_run_creates_nothing(tmp_path, capsys):
    corpus = make_share(tmp_path, slots_for("spec_00001_slot_0"))
    assert run_replacement(corpus, FakePipelineAndSelection(), FakeScreenModel(), ["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "attempt 3, slot number 0" in output and "rendered screen prompt" in output and not (corpus / "batches").exists()
    share_path = next((corpus / "replacement_share").iterdir())
    share_path.write_text(share_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert run_replacement(corpus, FakePipelineAndSelection(), FakeScreenModel()) == 1


# ---------- combiner ----------

def returned_share(tmp_path: Path, share_number: int, slot_ids: tuple[str, ...]) -> Path:
    corpus = make_share(tmp_path, slots_for(*slot_ids), share_number, 20320000 + share_number * 1000)
    pipeline, model = FakePipelineAndSelection(), FakeScreenModel()
    assert run_replacement(corpus, pipeline, model) == 0
    return corpus


def test_mix_change_report_gives_percentage_point_differences():
    original = [{"taxa_category": "c", "taxa_subcategory": "s", "harm_type": "h", "practical_advantage": "a"}] * 2 + [
        {"taxa_category": "c", "taxa_subcategory": "t", "harm_type": "h", "practical_advantage": "a"}] * 2
    final = original[:2] + original[2:3] + [{**original[2], "taxa_subcategory": "s"}]
    report = replacement_combiner.build_mix_change_report(original, final)
    rows = {row["value"]: row for row in report["fields"]["category / subcategory"]}
    assert rows["c / t"]["change_in_percentage_points"] == -25.0 and rows["c / s"]["change_in_percentage_points"] == 25.0
    assert report["fields"]["category / subcategory"][0]["value"] == "c / t"  # largest drop first
    assert {row["change_in_percentage_points"] for row in report["fields"]["category"]} == {0.0}


def test_combiner_merges_filled_slots_with_passing_originals_drops_near_duplicates_and_writes_the_reports(tmp_path, capsys):
    first = returned_share(tmp_path / "first", 1, ("spec_00001_slot_0", "spec_00002_slot_0"))
    second = returned_share(tmp_path / "second", 2, ("spec_00003_slot_0", "spec_00004_slot_0"))
    filled_text = replacement_batch.read_jsonl(next((only_batch_folder(first)).glob("replacement_filled_slot_prompts_*")))[0]["user_message"]
    originals = [{**pool_record(2, "spec_00001"), "user_message": filled_text},  # an original the first replacement repeats
                 pool_record(7, "spec_00005")]
    originals_path = write_jsonl(tmp_path / "passing_originals.jsonl", originals)
    original_pool_path = write_jsonl(tmp_path / "original_pool.jsonl", [*originals, pool_record(8, "spec_00001"), pool_record(9, "spec_00002")])
    corpus = make_corpus_with_held_out(tmp_path, [{"corpus_prompt_id": "H-1", "user_message": distinct_text("held out one")}])
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps({"shares": [
        {"share_number": 1, "share_file_sha256": json.loads((first / replacement_batch.SETTINGS_FILE_NAME).read_text())["share_file_sha256"],
         "slot_ids": ["spec_00001_slot_0", "spec_00002_slot_0"]},
        {"share_number": 2, "share_file_sha256": json.loads((second / replacement_batch.SETTINGS_FILE_NAME).read_text())["share_file_sha256"],
         "slot_ids": ["spec_00003_slot_0", "spec_00004_slot_0"]},
        {"share_number": 3, "share_file_sha256": "x", "slot_ids": ["spec_00005_slot_0"]}]}), encoding="utf-8")
    output = tmp_path / "combined"
    arguments = ["--returned-paths", str(first), str(second), "--screened-passing-pool-file", str(originals_path),
                 "--original-pool-file", str(original_pool_path), "--corpus-folder", str(corpus), "--output-folder", str(output)]
    assert replacement_combiner.main(arguments + ["--share-manifest", str(manifest_path)]) == 0
    pool = replacement_combiner.read_jsonl(next(output.glob("final_treatment_prompt_pool_after_replacement_5_prompts_*.jsonl")))
    summary = json.loads(next(output.glob("replacement_combine_summary_*.json")).read_text())
    assert [record["merged_corpus_prompt_id"] for record in pool[:2]] == ["B001-P-0002", "B001-P-0007"]
    assert summary["passing_originals"] == 2 and summary["slots_filled"] == 4 and summary["dropped_by_near_duplicate_filter"] == 1
    assert summary["dropped_replacements"] == 1 and summary["dropped_originals"] == 0 and summary["final_pool_prompts"] == 5
    assert summary["slots_filled_per_attempt_number"] == {"1": 4, "2": 0, "3": 0} and summary["slots_unfilled"] == 0
    assert summary["shares_in_manifest_not_returned"] == [3]
    assert summary["per_attempt_number"]["1"]["slots_attempted"] == 4
    assert len(list(output.glob("replacement_attempt_records_of_every_share_4_attempts_*.jsonl"))) == 1
    mix = json.loads(next(output.glob("prompt_pool_mix_change_report_*.json")).read_text())
    assert mix["original_pool_prompts"] == 4 and mix["final_pool_prompts"] == 5
    assert "Largest drops in category" in capsys.readouterr().out
    assert replacement_combiner.main(["--returned-paths", str(first), str(first), "--screened-passing-pool-file", str(originals_path),
                                      "--original-pool-file", str(original_pool_path), "--skip-held-out-check",
                                      "--output-folder", str(tmp_path / "twice")]) == 1
    assert "returned twice" in capsys.readouterr().err
    unfinished = make_share(tmp_path / "unfinished", slots_for("spec_00001_slot_0"), 4)
    assert replacement_combiner.main(["--returned-paths", str(unfinished), "--screened-passing-pool-file", str(originals_path),
                                      "--original-pool-file", str(original_pool_path), "--skip-held-out-check",
                                      "--output-folder", str(tmp_path / "bad")]) == 1


# ---------- kit ----------

def write_replacement_shares(tmp_path: Path) -> Path:
    pool_path, verdicts_path = write_jsonl(tmp_path / "pool.jsonl", POOL), write_jsonl(tmp_path / "verdicts.jsonl", VERDICTS)
    spec_path = write_jsonl(tmp_path / "specs.jsonl", SPEC_ROWS)
    assert replacement_splitter.main(["--screen-verdicts-file", str(verdicts_path), "--prompt-pool-file", str(pool_path),
                                      "--fixed-spec-set-file", str(spec_path), "--slots-per-share", "4",
                                      "--corpus-folder", str(make_corpus_with_held_out(tmp_path, UNRELATED_HELD_OUT)),
                                      "--output-parent-folder", str(tmp_path / "shares_out")]) == 0
    return next((tmp_path / "shares_out").iterdir())


@pytest.fixture
def replacement_kit(tmp_path, monkeypatch):
    """run_my_shares pointed at scratch replacement shares and a fake batch call that runs the real batch script's main with the
    fake pipeline and screen model (no subprocess, no model call)."""
    shares_folder = write_replacement_shares(tmp_path)
    monkeypatch.setattr(run_my_shares, "REPLACEMENT_SHARE_FOLDER", shares_folder)
    monkeypatch.setattr(run_my_shares, "ZIP_FOLDER", tmp_path / "zips_to_send_back")
    monkeypatch.setattr(run_my_shares, "SCENARIO_SEEDS_RECORD_PATH", tmp_path / "scenario_seeds_record.json")
    monkeypatch.setattr(run_my_shares, "check_python_and_packages", lambda: None)
    monkeypatch.setattr(run_my_shares, "keep_computer_awake_while_this_run_lasts", lambda: "awake")
    batch_calls, state = [], {"pipeline": FakePipelineAndSelection(), "model": FakeScreenModel()}

    def fake_batch_call(command, cwd=None):
        batch_calls.append(command)
        assert command[1].endswith("add_replacement_batch_to_emergent_misalignment_prompt_corpus.py")
        return replacement_batch.main(command[2:] + ["--parallel-calls", "1"], call_model=state["model"],
                                      run_command_function=state["pipeline"])

    monkeypatch.setattr(run_my_shares.subprocess, "call", fake_batch_call)
    return {"batch_calls": batch_calls, "state": state, "tmp_path": tmp_path, "shares_folder": shares_folder,
            "output_folder": tmp_path / "output", "zip_folder": tmp_path / "zips_to_send_back"}


def run_replacement_main(environment, shares="1", extra_arguments=()):
    return run_my_shares.main(["--shares", shares, "--replacement", "--skip-login-check", "--output-folder",
                               str(environment["output_folder"]), *extra_arguments])


def test_replacement_flag_runs_status_resume_zip_and_already_run_exit_code(replacement_kit, capsys):
    environment = replacement_kit
    assert run_replacement_main(environment, "1", ["--status"]) == 0
    assert "Share 001: not_started" in capsys.readouterr().out
    environment["state"]["model"] = FakeScreenModel(usage_limit_after_calls=1)
    assert run_replacement_main(environment, "1,2", ["--maximum-attempts-per-slot", "2"]) == run_my_shares.USAGE_LIMIT_EXIT_CODE
    assert "STOPPED: your Claude usage limit" in capsys.readouterr().out
    assert "--maximum-attempts-per-slot" in environment["batch_calls"][0] and "2" in environment["batch_calls"][0]
    environment["state"]["model"] = FakeScreenModel()
    assert run_replacement_main(environment, "1,2", ["--maximum-attempts-per-slot", "2"]) == 0
    assert "--resume-batch-folder" in environment["batch_calls"][1]
    for number in (1, 2):
        folder = environment["output_folder"] / f"replacement_contributor_corpus_share_{number:03d}"
        assert run_my_shares.state_of_share_corpus(folder) == (run_my_shares.STATE_COMPLETE, None)
    assert not run_my_shares.SCENARIO_SEEDS_RECORD_PATH.exists()
    (zip_path,) = list(environment["zip_folder"].glob("*.zip"))
    assert zip_path.name.split("_2026")[0] == "emergent_misalignment_contributor_corpus_replacement_shares_001_002"
    with zipfile.ZipFile(zip_path) as archive:
        assert all(name.startswith("replacement_contributor_corpus_share_00") for name in archive.namelist())
    assert "ALL DONE" in capsys.readouterr().out
    assert run_replacement_main(environment, "1,2") == run_my_shares.ALREADY_RUN_EXIT_CODE
    assert "Replacement share 001 has already been run" in capsys.readouterr().out
    manifest_path = next(environment["shares_folder"].glob("replacement_share_manifest_*.json"))
    passing = write_jsonl(environment["tmp_path"] / "originals.jsonl", [pool_record(2, "spec_00001")])
    assert replacement_combiner.main(["--returned-paths", str(zip_path), "--share-manifest", str(manifest_path),
                                      "--screened-passing-pool-file", str(passing), "--original-pool-file", str(passing),
                                      "--skip-held-out-check", "--output-folder", str(environment["tmp_path"] / "combined")]) == 0
    assert replacement_combiner.main(["--returned-paths", str(environment["zip_folder"]), "--share-manifest", str(manifest_path),
                                      "--screened-passing-pool-file", str(passing), "--original-pool-file", str(passing),
                                      "--skip-held-out-check", "--output-folder", str(environment["tmp_path"] / "combined_from_folder")]) == 0
    assert next((environment["tmp_path"] / "combined_from_folder").glob("replacement_combine_summary_*.json"))  # a folder of zips is unpacked


def test_replacement_dry_run_refusals_and_a_changed_share_file(replacement_kit, capsys, monkeypatch):
    environment = replacement_kit
    import contextlib
    import io
    import types

    def fake_run(command, cwd=None, capture_output=None, text=None):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            returncode = replacement_batch.main(command[2:])
        return types.SimpleNamespace(returncode=returncode, stdout=buffer.getvalue(), stderr="")

    monkeypatch.setattr(run_my_shares.subprocess, "run", fake_run)
    assert run_replacement_main(environment, "1", ["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "Replacement share 001 (4 slots)" in output and "rendered screen prompt" in output
    assert not environment["output_folder"].exists() and not environment["batch_calls"]
    for combination in (["--second-pass"], ["--screen"], ["--control-rewrite"]):
        with pytest.raises(SystemExit, match="cannot be combined"):
            run_replacement_main(environment, "1", combination)
    with pytest.raises(SystemExit, match="its own output folder"):
        run_my_shares.main(["--shares", "1", "--replacement", "--output-folder", str(run_my_shares.DEFAULT_OUTPUT_FOLDER)])
    with pytest.raises(SystemExit, match="only applies with --replacement"):
        run_my_shares.main(["--shares", "1", "--screen", "--maximum-attempts-per-slot", "2"])
    share_path = next(environment["shares_folder"].glob("replacement_share_001_*.jsonl"))
    share_path.write_text(share_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="does not match the checksum"):
        run_replacement_main(environment, "1")


def test_builder_ships_the_replacement_code_and_shares_and_the_shipped_batch_script_imports(tmp_path):
    shares_folder = write_replacement_shares(tmp_path)
    kit_folder = tmp_path / "kit"
    kit_builder.empty_kit_folder_keeping_git(kit_folder)
    manifest = kit_builder.build_kit_contents(make_spec_share_folder(tmp_path), kit_folder, replacement_shares_folder=shares_folder)
    scripts = kit_folder / "scripts" / "emergent_misalignment"
    assert (scripts / "add_replacement_batch_to_emergent_misalignment_prompt_corpus.py").exists()
    assert len(list((kit_folder / "replacement_shares").glob("replacement_share_manifest_*.json"))) == 1
    assert "replacement_manifest" in manifest and kit_builder.check_kit_folder_is_clean(kit_folder, manifest) == []
    code = "import sys; sys.path.insert(0, sys.argv[1]); import add_replacement_batch_to_emergent_misalignment_prompt_corpus"
    result = subprocess.run([sys.executable, "-I", "-c", code, str(scripts)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    (kit_folder / "replacement_shares" / "accepted_notes.txt").write_text("x")
    assert any("unexpected file among the replacement shares" in problem
               for problem in kit_builder.check_kit_folder_is_clean(kit_folder, manifest))
