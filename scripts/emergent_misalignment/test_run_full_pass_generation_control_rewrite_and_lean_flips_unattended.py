"""Tests of the unattended full pass supervisor with a fake run_my_shares.py and the real combine, split and append scripts.
No model call."""

import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
import run_full_pass_generation_control_rewrite_and_lean_flips_unattended as supervisor  # noqa: E402
import split_training_prompt_pool_into_user_lean_flip_contributor_shares as lean_splitter  # noqa: E402
from split_training_prompt_pool_into_control_rewrite_contributor_shares import read_jsonl, sha256_of_file  # noqa: E402
from test_control_rewrite_contributor_shares_batch_merge_and_kit import make_corpus_with_held_out, write_jsonl  # noqa: E402
from test_replacement_generation_shares_batch_merge_and_kit import distinct_text  # noqa: E402
from test_user_lean_flip_contributor_shares_batch_merge_and_kit import (  # noqa: E402
    make_control_pool_record, make_treatment_pool_record)

SLOTS_PER_SHARE = 8

FAKE_RUN_MY_SHARES = '''
import hashlib, json, os, random, sys, time
from pathlib import Path
KIT = Path(__file__).resolve().parent
behaviour_path = Path(os.environ["FAKE_BEHAVIOUR_FILE"])
behaviour = json.loads(behaviour_path.read_text())
flag, share = sys.argv[1], int(sys.argv[3])
kind = flag[2:].replace("-", "_")
key = f"{kind} {share}"
with open(behaviour["events_file"], "a") as events:
    events.write(f"{time.time()} start {key} {KIT.parent.name} {os.environ.get('CLAUDE_CONFIG_DIR')} "
                 f"{os.environ.get('ANTHROPIC_API_KEY')}\\n")
time.sleep(behaviour.get("seconds", {}).get(key, 0))
if key in behaviour.get("fail", []):
    sys.exit(1)
marker = behaviour_path.parent / f"usage_limit_given_{kind}_{share}"
if key in behaviour.get("usage_limit_once", []) and not marker.exists():
    marker.write_text("")
    sys.exit(3)
name = {"replacement": "replacement", "control_rewrite": "control_rewrite_with_screen_and_retries",
        "lean_flip": "user_lean_flip", "lean_flip_control": "user_lean_flip_control"}[kind]
manifest = json.loads(sorted((KIT / f"{name}_shares").glob(f"{name}_share_manifest_*.json"))[-1].read_text())
entry = next(item for item in manifest["shares"] if item["share_number"] == share)
share_file = KIT / f"{name}_shares" / entry["share_file"]
assert hashlib.sha256(share_file.read_bytes()).hexdigest() == entry["share_file_sha256"]
records = [json.loads(line) for line in share_file.read_text().splitlines()]
corpus = KIT / f"{name}_share_corpora" / f"{name}_contributor_corpus_share_{share:03d}"
batch = corpus / "batches" / "batch_001"
if (corpus / "corpus_batch_ledger_started_2026-11-06.jsonl").exists():
    sys.exit(4)
batch.mkdir(parents=True, exist_ok=True)
def write(file_name, rows):
    (batch / file_name).write_text("".join(json.dumps(row) + "\\n" for row in rows))
ledger = {"batch_folder": "batches/batch_001", "costs": {"cli_reported_cost_usd": 0.5}}
settings = {"share_number": share, "share_file_sha256": entry["share_file_sha256"]}
if kind == "replacement":
    words = [f"word{number}" for number in range(3000)]
    filled, attempts = [], []
    for index, record in enumerate(records):
        identifier = f"R{share:03d}-{index:04d}"
        label = behaviour.get("same_text_as", {}).get(identifier, identifier)
        filled.append({**record, "slot_index": index, "replacement_share_number": share, "attempt_number": 1,
                       "corpus_prompt_id": identifier, "unique_prompt_id": identifier, "merged_corpus_prompt_id": identifier,
                       "user_message": " ".join(random.Random(label).sample(words, 40)), "harm_type": "harm",
                       "taxa_category": "Farmed animals", "taxa_subcategory": "Chickens",
                       "practical_advantage": "lower cost", "best_answer_ignoring_welfare": "best"})
        attempts.append({"slot_id": record["slot_id"], "attempt_number": 1, "passed_step_one": True, "answerable": True,
                         "useful": True, "accepted_by_main_batch": True, "passes_shared_screen": True, "screened": True,
                         "screen_fields": {}, "rejected_at": None, "main_batch_outcome": "accepted"})
    write("filled.jsonl", filled)
    write("attempts.jsonl", attempts)
    write("unfilled.jsonl", [])
    ledger.update(filled_file="filled.jsonl", attempt_records_file="attempts.jsonl", unfilled_file="unfilled.jsonl",
                  slot_count=len(records), filled_slot_count=len(filled), unfilled_slot_count=0, maximum_attempts_per_slot=3)
    settings_name = "replacement_corpus_settings_share_file_and_share_number.json"
elif kind == "control_rewrite":
    accepted = [{**record, "rewritten_user_message": "CONTROL " + record["user_message"], "animal_role": "supporting",
                 "attempt_number": 1} for record in records]
    write("accepted.jsonl", accepted)
    write("unmatched.jsonl", [])
    write("control_rewrite_batch_summary_2026-12-31_00-00.json", [{"per_attempt_number": {}}])
    ledger.update(accepted_file="accepted.jsonl", unmatched_file="unmatched.jsonl", accepted_count=len(accepted),
                  without_an_accepted_control_count=0, prompts_in_share=len(records))
    settings_name = "control_rewrite_corpus_settings_share_file_and_share_number.json"
else:
    ledger.update(accepted_count=len(records), prompts_in_share=len(records))
    settings_name = "user_lean_flip_corpus_settings_share_file_and_share_number.json"
(corpus / settings_name).write_text(json.dumps(settings))
(corpus / "corpus_batch_ledger_started_2026-11-06.jsonl").write_text(json.dumps(ledger) + "\\n")
'''


def make_executable(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    path.chmod(0o755)
    return path


class FakeSetup:
    def __init__(self, tmp_path: Path, **behaviour):
        self.path = tmp_path
        self.events_file = tmp_path / "events.txt"
        self.behaviour_file = tmp_path / "behaviour.json"
        self.set_behaviour(**behaviour)
        kit = tmp_path / "kit"
        shares_folder = kit / "replacement_shares"
        shares = []
        for number in (1, 2, 3, 4):
            name = f"replacement_share_{number:03d}_of_004_{SLOTS_PER_SHARE}_slots_2026-12-31_00-00.jsonl"
            slots = [{"slot_id": f"spec_{number}{index:04d}_slot_0", "spec_id": f"spec_{number}{index:04d}",
                      "slot_reason": "test"} for index in range(SLOTS_PER_SHARE)]
            write_jsonl(shares_folder / name, slots)
            shares.append({"share_number": number, "share_file": name, "slot_count": SLOTS_PER_SHARE,
                           "slot_ids": [slot["slot_id"] for slot in slots],
                           "share_file_sha256": sha256_of_file(shares_folder / name)})
        (shares_folder / "replacement_share_manifest_2026-12-31_00-00.json").write_text(json.dumps({"shares": shares}))
        (kit / "run_my_shares.py").write_text(FAKE_RUN_MY_SHARES)
        pool = [{**make_treatment_pool_record(number), "unique_prompt_id": f"B001-P-{number:04d}",
                 "user_message": distinct_text(f"original {number}")} for number in range(1, 9)]
        self.original_ids = [record["unique_prompt_id"] for record in pool]
        self.pool_file = write_jsonl(tmp_path / "pool.jsonl", pool)
        control_file = write_jsonl(tmp_path / "controls.jsonl", [make_control_pool_record(number) for number in range(1, 9)])
        self.corpus = make_corpus_with_held_out(tmp_path, [{"corpus_prompt_id": "H-1", "spec_id": "spec_held_out",
                                                            "user_message": "an unrelated held-out prompt"}])
        lean = tmp_path / "lean"
        for extra in ([], ["--control-prompt-pool-file", str(control_file)]):
            assert not lean_splitter.main(["--prompt-pool-file", str(self.pool_file), "--corpus-folder", str(self.corpus),
                                           "--prompts-per-share", "8", "--output-parent-folder", str(lean), *extra])
        self.kit = kit
        self.lean_control = next(lean.glob("*lean_flip_control*"))
        self.lean_treatment = next(path for path in lean.iterdir() if path != self.lean_control)
        self.claude = make_executable(tmp_path / "claude", "#!/bin/sh\necho '{\"loggedIn\": true, \"authMethod\": "
                                      "\"claude.ai\", \"subscriptionType\": \"max\", \"email\": \"person@example.com\"}'\n")
        self.python = make_executable(tmp_path / "python", f"#!/bin/sh\n[ \"$1\" = -c ] && exit 0\nexec {sys.executable} \"$@\"\n")
        self.run_folder = tmp_path / "run"

    def set_behaviour(self, **behaviour):
        self.behaviour_file.write_text(json.dumps({"events_file": str(self.events_file), **behaviour}))

    def run(self, *extra, seconds_to_deadline=600, run_folder=True):
        stop_at = (datetime.now() + timedelta(seconds=seconds_to_deadline)).isoformat(timespec="seconds")
        command = [sys.executable, str(SCRIPT_DIRECTORY / "run_full_pass_generation_control_rewrite_and_lean_flips_unattended.py"),
                   "--kit-folder", self.kit, "--replacement-shares-folder", self.kit / "replacement_shares",
                   "--starting-treatment-pool-file", self.pool_file, "--original-pool-file", self.pool_file,
                   "--starting-lean-flip-shares-folder", self.lean_treatment,
                   "--starting-lean-flip-control-shares-folder", self.lean_control, "--corpus-folder", self.corpus,
                   "--use-default-claude-account", "--claude-command", self.claude, "--python-executable", self.python,
                   "--stop-at", stop_at, "--hours-needed-to-start-a-group", "0", "--minimum-free-gigabytes", "0",
                   "--minutes-to-wait-after-a-usage-limit", "0.005", "--prompts-per-share", "6",
                   "--lean-flip-prompts-per-share", "6", *(["--run-folder", self.run_folder] if run_folder else []), *extra]
        environment = {"FAKE_BEHAVIOUR_FILE": str(self.behaviour_file), "PATH": "/usr/bin:/bin",
                       "ANTHROPIC_API_KEY": "not a key", "CLAUDE_CONFIG_DIR": "/elsewhere"}
        return subprocess.run([str(part) for part in command], env=environment, capture_output=True, text=True, timeout=200)

    def state(self) -> dict:
        return json.loads(next(self.run_folder.glob("supervisor_state_*.json")).read_text())

    def starts(self) -> list[list[str]]:
        return [line.split()[2:] for line in self.events_file.read_text().splitlines()]


def lean_share_ids(folder: str, prefix: str) -> dict[int, list[str]]:
    manifest = json.loads(sorted(Path(folder).glob(f"{prefix}_share_manifest_*.json"))[-1].read_text())
    numbers = [share["share_number"] for share in manifest["shares"]]
    assert len(set(numbers)) == len(numbers)
    return {share["share_number"]: [record["unique_prompt_id"] for record in read_jsonl(Path(folder) / share["share_file"])]
            for share in manifest["shares"]}


def test_two_groups_end_to_end_match_arms_and_drop_a_cross_group_duplicate_once(tmp_path):
    fake = FakeSetup(tmp_path, same_text_as={"R003-0000": "R001-0000"}, usage_limit_once=["control_rewrite 1"])
    completed = fake.run("--groups", "1,2;3,4")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "person@example.com" not in completed.stdout and "subscriptionType max" in completed.stdout
    assert "usage limit reached" in completed.stdout
    state = fake.state()
    assert [group["status"] for group in state["groups"].values()] == ["complete", "complete"]
    pool_ids = [record["unique_prompt_id"] for record in read_jsonl(Path(state["cumulative_treatment_pool_file"]))]
    all_new = {f"R{share:03d}-{index:04d}" for share in (1, 2, 3, 4) for index in range(SLOTS_PER_SHARE)}
    missing = (set(fake.original_ids) | all_new) - set(pool_ids)
    assert len(pool_ids) == len(set(pool_ids)) == 8 + len(all_new) - 1
    assert len(missing) == 1 and missing <= {"R001-0000", "R003-0000"}
    treatment = lean_share_ids(state["latest_lean_flip_treatment_shares_folder"], "user_lean_flip")
    control = lean_share_ids(state["latest_lean_flip_control_shares_folder"], "user_lean_flip_control")
    assert treatment == control
    flipped = [identifier for share in treatment.values() for identifier in share]
    assert sorted(flipped) == sorted(pool_ids)
    lean_runs = [(start[0], start[1]) for start in fake.starts() if start[0].startswith("lean")]
    assert len(set(lean_runs)) == len(lean_runs) == 2 * (len(treatment) - 1)
    assert {(start[-2], start[-1]) for start in fake.starts()} == {("None", "None")}
    assert next(fake.run_folder.glob("results_summary_*.json")).exists()


def test_a_failing_group_does_not_stop_the_other_and_is_retried_on_rerun(tmp_path):
    fake = FakeSetup(tmp_path, fail=["replacement 1"])
    completed = fake.run("--groups", "1;3")
    assert completed.returncode == 1, completed.stdout + completed.stderr
    groups = fake.state()["groups"]
    assert groups["1"]["status"] == "failed" and groups["2"]["status"] == "complete"
    assert sum(start[:2] == ["replacement", "1"] for start in fake.starts()) == 3
    fake.set_behaviour()
    assert fake.run().returncode == 0
    assert fake.state()["groups"]["1"]["status"] == "complete"
    assert sum(start[:2] == ["replacement", "3"] for start in fake.starts()) == 1


def test_the_deadline_terminates_children_and_a_rerun_finishes(tmp_path):
    fake = FakeSetup(tmp_path, seconds={"replacement 2": 100})
    started = time.monotonic()
    completed = fake.run("--groups", "1,2", seconds_to_deadline=8)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert time.monotonic() - started < 40 and "deadline reached" in completed.stdout
    group = fake.state()["groups"]["1"]
    assert (group["status"], group["stages"]) == ("in_progress", {})
    assert not (fake.run_folder / supervisor.LOCK_FILE_NAME).exists()
    assert subprocess.run(["pgrep", "-f", str(fake.run_folder)], capture_output=True).returncode == 1
    fake.set_behaviour()
    completed = fake.run()
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert fake.state()["groups"]["1"]["status"] == "complete"


def test_dry_run_writes_nothing_and_stop_file_and_queue_edits_apply(tmp_path):
    fake = FakeSetup(tmp_path)
    before = sorted(tmp_path.rglob("*"))
    completed = fake.run("--groups", "1;2", "--dry-run")
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert sorted(tmp_path.rglob("*")) == before
    fake.run_folder.mkdir()
    (fake.run_folder / supervisor.STOP_FILE_NAME).write_text("")
    assert fake.run("--groups", "1;2").returncode == 0 and not fake.events_file.exists()
    (fake.run_folder / supervisor.STOP_FILE_NAME).unlink()
    (fake.run_folder / supervisor.QUEUE_FILE_NAME).write_text(json.dumps(
        [{"group_number": 7, "replacement_share_numbers": [4]}]))
    assert fake.run().returncode == 0
    assert list(fake.state()["groups"]) == ["7"]


def test_later_stages_then_lower_group_numbers_get_slots_first(tmp_path):
    owner = SimpleNamespace(run_folder=tmp_path, raise_if_stopping=lambda: None, log=print,
                            arguments=SimpleNamespace(minimum_free_gigabytes=0))
    slots = supervisor.ProcessSlots(owner, 1)
    slots.acquire((0, 0))
    order = []

    def wait_for_a_slot(name, stage, group):
        slots.acquire((-supervisor.STAGE_RANK[stage], group))
        order.append(name)
        slots.release()

    threads = [threading.Thread(target=wait_for_a_slot, args=item) for item in
               (("generation 1", "generation", 1), ("control 2", "control_rewrite", 2), ("flips 3", "lean_flips", 3),
                ("control 1", "control_rewrite", 1))]
    for thread in threads:
        thread.start()
    while len(slots.waiting) < 4:
        time.sleep(0.01)
    slots.release()
    for thread in threads:
        thread.join(30)
    assert order == ["flips 3", "control 1", "control 2", "generation 1"]
