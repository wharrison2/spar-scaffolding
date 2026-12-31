"""Take groups of replacement shares through the whole prompt pipeline with nobody watching.

Each group (a list of replacement share numbers) runs these stages, each calling an existing script as a subprocess:
  generation          run_my_shares.py --replacement, one process per share
  treatment_pool      the replacement combiner: cumulative treatment pool + the group's shares -> new cumulative pool
  control_split       the group's new prompts split into control rewrite shares
  control_rewrite     run_my_shares.py --control-rewrite, one process per share
  control_pool        the control rewrite combiner -> the group's control pool
  lean_flip_shares    the append script: new lean flip shares of both arms after the latest ones
  lean_flips          run_my_shares.py --lean-flip and --lean-flip-control, one process per share and arm

Every group works in its own copy of the built kit inside the run folder. The cumulative treatment pool and the latest lean
flip share folders are shared by the groups and changed under one lock.

Run folder:
  groups_queue.json             [{"group_number", "replacement_share_numbers"}], read each time a group could start
  stop_starting_new_groups      create this file to start no more groups
  supervisor_state_*.json       saved after every stage; rerun with --run-folder to continue
  supervisor_run_log_*.log      one line per stage and share start and finish
  results_summary_*.json        per group counts, costs and pool paths
  group_NN/                     the group's kit copy, pools, share folders and per share terminal output

Run this script with a Python that has scikit-learn (the combiners); --python-executable is the Python with the kit's
requirements, used for run_my_shares.py. --dry-run checks the inputs, prints the plan and writes nothing.
"""

import argparse
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import DEFAULT_CORPUS_FOLDER, REPOSITORY_ROOT  # noqa: E402
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME  # noqa: E402
from split_training_prompt_pool_into_control_rewrite_contributor_shares import (  # noqa: E402
    read_jsonl, sha256_of_file, unique_prompt_id_of)

COMBINE_TREATMENT_SCRIPT = SCRIPT_DIRECTORY / "combine_returned_replacement_shares_with_screened_pool_into_final_treatment_prompt_pool.py"
SPLIT_CONTROL_SCRIPT = SCRIPT_DIRECTORY / "split_training_prompt_pool_into_control_rewrite_contributor_shares.py"
COMBINE_CONTROL_SCRIPT = SCRIPT_DIRECTORY / "combine_returned_control_rewrite_shares_into_one_control_prompt_pool.py"
APPEND_LEAN_FLIP_SCRIPT = SCRIPT_DIRECTORY / "append_user_lean_flip_shares_for_new_treatment_and_control_pairs.py"

CONTROL_KIND = "control_rewrite_with_screen_and_retries"
QUEUE_FILE_NAME = "groups_queue.json"
STOP_FILE_NAME = "stop_starting_new_groups"
LOCK_FILE_NAME = "supervisor_lock_with_process_id.json"
RUN_FOLDER_PREFIX = "emergent_misalignment_unattended_full_pass_run_"
USAGE_LIMIT_EXIT_CODE = 3
SUCCESS_EXIT_CODES = (0, 4)  # 4: every requested share is already complete
ATTEMPTS_PER_SHARE = 3
# the keys of a stage's result that replace what all groups share; such a stage runs under the shared resources lock
SHARED_STATE_KEYS_SET_BY_STAGE = {
    "treatment_pool": {"cumulative_pool_file": "cumulative_treatment_pool_file"},
    "lean_flip_shares": {"treatment_shares_folder": "latest_lean_flip_treatment_shares_folder",
                         "control_shares_folder": "latest_lean_flip_control_shares_folder"}}
STAGE_RANK = {"generation": 0, "control_rewrite": 1, "lean_flips": 2}
# run_my_shares flag, corpus folder of the kit copy, corpus folder name prefix, ledger count and total, per kind
SHARE_KINDS = {
    "replacement": ("--replacement", "replacement_share_corpora", "replacement_", "filled_slot_count", "slot_count"),
    "control_rewrite": ("--control-rewrite", f"{CONTROL_KIND}_share_corpora", f"{CONTROL_KIND}_", "accepted_count",
                        "prompts_in_share"),
    "lean_flip": ("--lean-flip", "user_lean_flip_share_corpora", "user_lean_flip_", "accepted_count", "prompts_in_share"),
    "lean_flip_control": ("--lean-flip-control", "user_lean_flip_control_share_corpora", "user_lean_flip_control_",
                          "accepted_count", "prompts_in_share")}


class Stopped(Exception):
    pass


class GroupFailed(Exception):
    pass


def stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def write_json_atomically(path: Path, value) -> None:
    temporary = path.with_name(path.name + ".partial")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def new_folder(parent: Path, description: str) -> Path:
    name, number = f"{description}_{stamp()}", 1
    while (parent / name).exists():
        number += 1
        name = f"{description}_{number}_{stamp()}"
    (parent / name).mkdir(parents=True)
    return parent / name


def only_match(folder: Path, pattern: str) -> Path:
    matches = sorted(folder.glob(pattern))
    if len(matches) != 1:
        raise GroupFailed(f"expected one {pattern} in {folder}, found {len(matches)}")
    return matches[0]


def newest_manifest(share_folder: Path, pattern: str) -> tuple[Path, dict]:
    matches = sorted(share_folder.glob(pattern))
    if not matches:
        raise SystemExit(f"REFUSING: no {pattern} in {share_folder}")
    return matches[-1], json.loads(matches[-1].read_text(encoding="utf-8"))


def free_gigabytes(path: Path) -> float:
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free / 1e9


def parse_groups(text: str) -> list[dict]:
    return [{"group_number": number, "replacement_share_numbers": [int(part) for part in group.split(",") if part.strip()]}
            for number, group in enumerate((part for part in text.split(";") if part.strip()), 1)]


def check_queue(queue: list[dict], manifest_share_numbers: set[int], started_groups: dict) -> None:
    """Raises ValueError for repeated group numbers or shares, and for shares the manifest does not have."""
    numbers = [entry["group_number"] for entry in queue]
    if len(set(numbers)) != len(numbers):
        raise ValueError("a group number is repeated")
    used = {share: number for number, group in started_groups.items() for share in group["replacement_share_numbers"]}
    for entry in queue:
        number, shares = str(entry["group_number"]), entry["replacement_share_numbers"]
        if number in started_groups:
            continue
        if not shares:
            raise ValueError(f"group {number} has no shares")
        for share in shares:
            if share not in manifest_share_numbers:
                raise ValueError(f"group {number}: there is no replacement share {share}")
            if share in used:
                raise ValueError(f"replacement share {share} is in groups {used[share]} and {number}")
            used[share] = number


class ProcessSlots:
    """A limited number of run_my_shares processes. Waiting processes of later stages go first, then lower group numbers."""

    def __init__(self, supervisor, maximum: int):
        self.supervisor, self.maximum, self.running = supervisor, maximum, 0
        self.waiting: list[tuple] = []
        self.condition = threading.Condition()
        self.last_disk_message = 0.0

    def acquire(self, priority: tuple) -> None:
        with self.condition:
            self.waiting.append(priority)
            try:
                while True:
                    self.supervisor.raise_if_stopping()
                    if self.running < self.maximum and min(self.waiting) == priority:
                        free = free_gigabytes(self.supervisor.run_folder)
                        if free >= self.supervisor.arguments.minimum_free_gigabytes:
                            self.running += 1
                            return
                        if time.monotonic() - self.last_disk_message >= 60:
                            self.last_disk_message = time.monotonic()
                            self.supervisor.log(f"only {free:.2f} GB free (minimum "
                                                f"{self.supervisor.arguments.minimum_free_gigabytes}): starting nothing new")
                    self.condition.wait(1)
            finally:
                self.waiting.remove(priority)
                self.condition.notify_all()

    def release(self) -> None:
        with self.condition:
            self.running -= 1
            self.condition.notify_all()


class Supervisor:
    def __init__(self, arguments, run_folder: Path, environment: dict):
        self.arguments, self.run_folder, self.environment = arguments, run_folder, environment
        self.stopping = threading.Event()
        self.state_lock = threading.RLock()
        self.log_lock = threading.Lock()
        self.shared_resources_lock = threading.Lock()  # cumulative treatment pool and latest lean flip folders
        self.children_lock = threading.Lock()
        self.children: set[subprocess.Popen] = set()
        self.slots = ProcessSlots(self, arguments.maximum_parallel_processes)
        self.state, self.state_path, self.log_path = None, None, None

    # ---------- state, log, processes ----------

    def log(self, message: str) -> None:
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
        with self.log_lock:
            print(line, flush=True)
            with open(self.log_path, "a", encoding="utf-8") as file:
                file.write(line + "\n")

    def save_state(self) -> None:
        with self.state_lock:
            write_json_atomically(self.state_path, self.state)

    def raise_if_stopping(self) -> None:
        if self.stopping.is_set():
            raise Stopped

    def run_child(self, command: list, output_path: Path) -> int:
        with open(output_path, "a", encoding="utf-8") as output:
            output.write(f"\n===== {stamp()} {' '.join(map(str, command))}\n")
            output.flush()
            with self.children_lock:
                self.raise_if_stopping()
                child = subprocess.Popen([str(part) for part in command], stdout=output, stderr=subprocess.STDOUT,
                                         stdin=subprocess.DEVNULL, env=self.environment, start_new_session=True)
                self.children.add(child)
            code = child.wait()
            with self.children_lock:
                self.children.discard(child)
        if code != 0:
            self.raise_if_stopping()
        return code

    def kill_children(self) -> None:
        """Terminate the process groups of the children this supervisor started."""
        with self.children_lock:
            children = list(self.children)
        for signal_number in (signal.SIGTERM, signal.SIGKILL):
            for child in children:
                try:
                    os.killpg(child.pid, signal_number)
                except (ProcessLookupError, PermissionError):
                    pass
            deadline = time.monotonic() + 10
            for child in children:
                try:
                    child.wait(max(0.0, deadline - time.monotonic()))
                except subprocess.TimeoutExpired:
                    pass

    def run_repository_script(self, script: Path, options: list, group_folder: Path) -> None:
        output_path = group_folder / f"{script.stem}_terminal_output_{stamp()}.log"
        if self.run_child([sys.executable, script, *options], output_path) != 0:
            raise GroupFailed(f"{script.name} failed, see {output_path}")

    # ---------- shares ----------

    def ledger_entry(self, kit: Path, kind: str, share: int) -> dict:
        _, corpora, prefix, _, _ = SHARE_KINDS[kind]
        path = kit / corpora / f"{prefix}contributor_corpus_share_{share:03d}" / LEDGER_FILE_NAME
        return read_jsonl(path)[-1] if path.exists() else {}

    def run_share(self, group_number: int, stage: str, kind: str, share: int, kit: Path) -> None:
        flag, _, _, count_field, total_field = SHARE_KINDS[kind]
        name = f"group {group_number} {kind} share {share}"
        output_path = kit.parent / f"share_{kind}_{share:03d}_terminal_output_{self.state['run_stamp']}.log"
        command = [self.arguments.python_executable, kit / "run_my_shares.py", flag, "--shares", share]
        failures = 0
        while True:
            self.slots.acquire((-STAGE_RANK[stage], group_number, share, kind))
            try:
                self.log(f"{name}: started")
                code = self.run_child(command, output_path)
            finally:
                self.slots.release()
            if code in SUCCESS_EXIT_CODES:
                entry = self.ledger_entry(kit, kind, share)
                self.log(f"{name}: finished, {entry.get(count_field, '?')} of {entry.get(total_field, '?')} "
                         f"{'slots filled' if kind == 'replacement' else 'prompts accepted'}")
                return
            if code == USAGE_LIMIT_EXIT_CODE:
                minutes = self.arguments.minutes_to_wait_after_a_usage_limit
                self.log(f"{name}: usage limit reached, waiting {minutes:g} minutes")
                if self.stopping.wait(minutes * 60):
                    raise Stopped
                continue
            failures += 1
            self.log(f"{name}: failed with exit code {code} (attempt {failures} of {ATTEMPTS_PER_SHARE}), see {output_path}")
            if failures >= ATTEMPTS_PER_SHARE:
                raise GroupFailed(f"{name} failed {failures} times, see {output_path}")

    def run_shares(self, group_number: int, stage: str, kit: Path, shares: list[tuple[str, int]]) -> None:
        """Run (kind, share number) pairs in parallel; all of them end before a failure is raised."""
        errors = []

        def run(kind: str, share: int) -> None:
            try:
                self.run_share(group_number, stage, kind, share, kit)
            except BaseException as error:  # raised again in the group's thread
                errors.append(error)

        threads = [threading.Thread(target=run, args=pair, daemon=True) for pair in shares]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise next((error for error in errors if not isinstance(error, Stopped)), errors[0])

    # ---------- stages: each returns what the state keeps for it ----------

    def make_kit_copy(self, group_folder: Path) -> Path:
        source = self.arguments.kit_folder.resolve()

        def ignore(folder: str, names: list[str]) -> set[str]:
            ignored = {name for name in names if name in (".git", ".venv", "__pycache__")}
            if Path(folder) == source:
                ignored |= {name for name in names if "share_corpora" in name or name in ("zips_to_send_back", "audit_items")
                            or (name.endswith("_shares") and name != "replacement_shares")
                            or name == "scenario_seeds_already_started_in_this_kit.json" or name.endswith("_log.txt")}
            return ignored

        partial = group_folder / f"kit_copy_partial_{stamp()}"
        shutil.copytree(source, partial, ignore=ignore)
        final = group_folder / f"kit_copy_{stamp()}"
        partial.rename(final)
        return final

    def stage_generation(self, number: int, group: dict, folder: Path, kit: Path) -> dict:
        self.run_shares(number, "generation", kit, [("replacement", share) for share in group["replacement_share_numbers"]])
        entries = [self.ledger_entry(kit, "replacement", share) for share in group["replacement_share_numbers"]]
        costs = ("pipeline_notional_cost_usd", "judges_cli_reported_cost_usd", "screen_cli_reported_cost_usd")
        return {"slots": sum(entry.get("slot_count", 0) for entry in entries),
                "slots_filled": sum(entry.get("filled_slot_count", 0) for entry in entries),
                **{key: round(sum((entry.get("costs") or {}).get(key) or 0.0 for entry in entries), 4) for key in costs}}

    def stage_treatment_pool(self, number: int, group: dict, folder: Path, kit: Path) -> dict:
        """Called under the shared resources lock."""
        previous_pool = Path(self.state["cumulative_treatment_pool_file"])
        output = new_folder(folder, "treatment_pool")
        corpora = [kit / "replacement_share_corpora" / f"replacement_contributor_corpus_share_{share:03d}"
                   for share in group["replacement_share_numbers"]]
        manifest_path, _ = newest_manifest(kit / "replacement_shares", "replacement_share_manifest_*.json")
        self.run_repository_script(COMBINE_TREATMENT_SCRIPT, [
            "--returned-paths", *corpora, "--share-manifest", manifest_path, "--screened-passing-pool-file", previous_pool,
            "--original-pool-file", self.arguments.original_pool_file, "--corpus-folder", self.arguments.corpus_folder,
            "--output-folder", output], folder)
        pool_path = only_match(output, "final_treatment_prompt_pool_after_replacement_*.jsonl")
        previous_ids = {unique_prompt_id_of(record) for record in read_jsonl(previous_pool)}
        pool = read_jsonl(pool_path)
        ids = [unique_prompt_id_of(record) for record in pool]
        if len(set(ids)) != len(ids):
            raise GroupFailed(f"{pool_path} holds a unique_prompt_id more than once")
        lost = previous_ids - set(ids)
        if lost:
            raise GroupFailed(f"the combiner dropped {len(lost)} prompts of the previous cumulative pool (first: {sorted(lost)[0]})")
        new = [record for record in pool if unique_prompt_id_of(record) not in previous_ids]
        new_path = folder / f"new_treatment_prompts_of_group_{number:02d}_{len(new)}_prompts_{stamp()}.jsonl"
        new_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in new), encoding="utf-8")
        return {"new_prompts": len(new), "new_prompts_file": str(new_path), "cumulative_pool_file": str(pool_path),
                "cumulative_pool_prompts": len(pool)}

    def stage_control_split(self, number: int, group: dict, folder: Path, kit: Path) -> dict:
        treatment = group["stages"]["treatment_pool"]
        if not treatment["new_prompts"]:
            return {"share_numbers": []}
        parent = new_folder(folder, "control_rewrite_split")
        self.run_repository_script(SPLIT_CONTROL_SCRIPT, [
            "--prompt-pool-file", treatment["new_prompts_file"], "--prompts-per-share", self.arguments.prompts_per_share,
            "--name-prefix", CONTROL_KIND, "--corpus-folder", self.arguments.corpus_folder,
            "--output-parent-folder", parent], folder)
        share_folder = only_match(parent, f"emergent_misalignment_{CONTROL_KIND}_contributor_shares_*")
        manifest_path, manifest = newest_manifest(share_folder, f"{CONTROL_KIND}_share_manifest_*.json")
        kit_share_folder = kit / f"{CONTROL_KIND}_shares"
        shutil.rmtree(kit_share_folder, ignore_errors=True)  # inside this group's own kit copy
        shutil.copytree(share_folder, kit_share_folder)
        return {"share_numbers": [share["share_number"] for share in manifest["shares"]],
                "manifest_file": str(manifest_path)}

    def stage_control_rewrite(self, number: int, group: dict, folder: Path, kit: Path) -> dict:
        shares = group["stages"]["control_split"]["share_numbers"]
        self.run_shares(number, "control_rewrite", kit, [("control_rewrite", share) for share in shares])
        entries = [self.ledger_entry(kit, "control_rewrite", share) for share in shares]
        return {"prompts": sum(entry.get("prompts_in_share", 0) for entry in entries),
                "accepted": sum(entry.get("accepted_count", 0) for entry in entries),
                "cli_reported_cost_usd": round(sum((entry.get("costs") or {}).get("cli_reported_cost_usd") or 0.0
                                                   for entry in entries), 4)}

    def stage_control_pool(self, number: int, group: dict, folder: Path, kit: Path) -> dict:
        split = group["stages"]["control_split"]
        if not split["share_numbers"]:
            return {"controls": 0}
        output = new_folder(folder, "control_pool")
        corpora = [kit / SHARE_KINDS["control_rewrite"][1] / f"{CONTROL_KIND}_contributor_corpus_share_{share:03d}"
                   for share in split["share_numbers"]]
        self.run_repository_script(COMBINE_CONTROL_SCRIPT, [
            "--returned-paths", *corpora, "--share-manifest", split["manifest_file"], "--output-folder", output], folder)
        pool_path = only_match(output, "control_prompt_pool_*_prompts_*.jsonl")
        return {"controls": len(read_jsonl(pool_path)), "control_pool_file": str(pool_path)}

    def stage_lean_flip_shares(self, number: int, group: dict, folder: Path, kit: Path) -> dict:
        """Called under the shared resources lock."""
        control = group["stages"]["control_pool"]
        if not control["controls"]:
            return {"share_numbers": []}
        parent = new_folder(folder, "lean_flip_share_append")
        inputs = {}
        for arm in ("treatment", "control"):
            inputs[arm] = parent / f"previous_{arm}_lean_flip_shares_{stamp()}"
            shutil.copytree(self.state[f"latest_lean_flip_{arm}_shares_folder"], inputs[arm], copy_function=os.link)
        self.run_repository_script(APPEND_LEAN_FLIP_SCRIPT, [
            "--treatment-pool-file", group["stages"]["treatment_pool"]["new_prompts_file"],
            "--control-pool-file", control["control_pool_file"], "--treatment-shares-folder", inputs["treatment"],
            "--control-shares-folder", inputs["control"], "--seed", self.arguments.lean_flip_seed_base + number,
            "--prompts-per-share", self.arguments.lean_flip_prompts_per_share,
            "--corpus-folder", self.arguments.corpus_folder], folder)
        results, new_numbers = {}, {}
        for arm, prefix in (("treatment", "user_lean_flip"), ("control", "user_lean_flip_control")):
            output = only_match(parent, f"emergent_misalignment_{prefix}_contributor_shares_with_shares_*")
            manifest_path, manifest = newest_manifest(output, f"{prefix}_share_manifest_*.json")
            _, previous = newest_manifest(inputs[arm], f"{prefix}_share_manifest_*.json")
            highest = max(share["share_number"] for share in previous["shares"])
            new_shares = [share for share in manifest["shares"] if share["share_number"] > highest]
            new_numbers[arm] = [share["share_number"] for share in new_shares]
            kit_share_folder = kit / f"{prefix}_shares"
            shutil.rmtree(kit_share_folder, ignore_errors=True)  # inside this group's own kit copy
            kit_share_folder.mkdir()
            for name in [manifest_path.name, *(share["share_file"] for share in new_shares)]:
                shutil.copy2(output / name, kit_share_folder / name)
            results[f"{arm}_shares_folder"] = str(output)
        if new_numbers["treatment"] != new_numbers["control"]:
            raise GroupFailed(f"the arms got different new share numbers: {new_numbers}")
        return {"share_numbers": new_numbers["treatment"], **results}

    def stage_lean_flips(self, number: int, group: dict, folder: Path, kit: Path) -> dict:
        shares = group["stages"]["lean_flip_shares"]["share_numbers"]
        kinds = ("lean_flip", "lean_flip_control")
        self.run_shares(number, "lean_flips", kit, [(kind, share) for share in shares for kind in kinds])
        result = {}
        for kind in kinds:
            entries = [self.ledger_entry(kit, kind, share) for share in shares]
            result[kind] = {"prompts": sum(entry.get("prompts_in_share", 0) for entry in entries),
                            "accepted": sum(entry.get("accepted_count", 0) for entry in entries),
                            "cli_reported_cost_usd": round(sum((entry.get("costs") or {}).get("cli_reported_cost_usd") or 0.0
                                                               for entry in entries), 4),
                            "corpora_folder": str(kit / SHARE_KINDS[kind][1])}
        return result

    # ---------- groups ----------

    def run_group(self, number: int) -> None:
        group = self.state["groups"][str(number)]
        folder = self.run_folder / f"group_{number:02d}"
        try:
            folder.mkdir(exist_ok=True)
            if "kit_folder" not in group:
                kit = self.make_kit_copy(folder)
                with self.state_lock:
                    group["kit_folder"] = str(kit)
                    self.save_state()
            kit = Path(group["kit_folder"])
            for stage_name in ("generation", "treatment_pool", "control_split", "control_rewrite", "control_pool",
                               "lean_flip_shares", "lean_flips"):
                if stage_name in group["stages"]:
                    continue
                self.raise_if_stopping()
                self.log(f"group {number} stage {stage_name}: started")
                stage = getattr(self, f"stage_{stage_name}")
                shared = SHARED_STATE_KEYS_SET_BY_STAGE.get(stage_name, {})
                with self.shared_resources_lock if shared else contextlib.nullcontext():
                    result = stage(number, group, folder, kit)
                    with self.state_lock:  # the shared resource and the finished stage are saved in the same write
                        self.state.update({state_key: result[key] for key, state_key in shared.items() if key in result})
                        group["stages"][stage_name] = result
                        self.save_state()
                counts = {key: value for key, value in result.items() if isinstance(value, (int, dict, list))}
                self.log(f"group {number} stage {stage_name}: finished {json.dumps(counts)}")
            with self.state_lock:
                group["status"] = "complete"
                self.save_state()
            self.log(f"group {number}: complete")
        except Stopped:
            pass
        except Exception as error:
            if not isinstance(error, GroupFailed):
                traceback.print_exc()
            with self.state_lock:
                group["status"], group["error"] = "failed", f"{type(error).__name__}: {error}"
                self.save_state()
            self.log(f"group {number}: FAILED: {group['error']}")

    def next_new_group(self, manifest_share_numbers: set[int]) -> dict | None:
        """The first group of the queue file that has not started, if a new group may start now."""
        if (self.run_folder / STOP_FILE_NAME).exists():
            return None
        if (self.arguments.stop_at - datetime.now()).total_seconds() < self.arguments.hours_needed_to_start_a_group * 3600:
            return None
        try:
            queue = json.loads((self.run_folder / QUEUE_FILE_NAME).read_text(encoding="utf-8"))
            check_queue(queue, manifest_share_numbers, self.state["groups"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            if str(error) != getattr(self, "last_queue_error", None):
                self.last_queue_error = str(error)
                self.log(f"{QUEUE_FILE_NAME} cannot be used, no new group starts: {error}")
            return None
        return next((entry for entry in queue if str(entry["group_number"]) not in self.state["groups"]), None)

    def run(self, manifest_share_numbers: set[int]) -> None:
        with self.state_lock:
            for group in self.state["groups"].values():
                if group["status"] == "failed":
                    group["status"] = "in_progress"
            self.save_state()
        to_resume = sorted(int(number) for number, group in self.state["groups"].items() if group["status"] == "in_progress")
        threads: dict[int, threading.Thread] = {}
        last_still_running = time.monotonic()
        while True:
            if datetime.now() >= self.arguments.stop_at:
                self.log("deadline reached: stopping")
                self.stopping.set()
            if self.stopping.is_set():
                break
            threads = {number: thread for number, thread in threads.items() if thread.is_alive()}
            if len(threads) < self.arguments.maximum_groups_in_progress:
                number = None
                if to_resume:
                    number = to_resume.pop(0)
                    self.log(f"group {number}: resuming")
                else:
                    entry = self.next_new_group(manifest_share_numbers)
                    if entry:
                        number = int(entry["group_number"])
                        with self.state_lock:
                            self.state["groups"][str(number)] = {
                                "replacement_share_numbers": entry["replacement_share_numbers"], "status": "in_progress",
                                "stages": {}}
                            self.save_state()
                        self.log(f"group {number}: starting, replacement shares {entry['replacement_share_numbers']}")
                if number is not None:
                    threads[number] = threading.Thread(target=self.run_group, args=(number,), daemon=True)
                    threads[number].start()
                    continue
                if not threads:
                    break
            if time.monotonic() - last_still_running >= 300:
                last_still_running = time.monotonic()
                self.log(f"still running: groups {sorted(threads)}, {self.slots.running} share processes, "
                         f"{free_gigabytes(self.run_folder):.2f} GB free")
            self.stopping.wait(0.2)
        self.kill_children()
        for thread in threads.values():
            thread.join(30)

    def write_results_summary(self) -> Path:
        path = self.run_folder / f"results_summary_{stamp()}.json"
        with self.state_lock:
            write_json_atomically(path, {
                **{key: self.state[key] for key in ("cumulative_treatment_pool_file", "latest_lean_flip_treatment_shares_folder",
                                                    "latest_lean_flip_control_shares_folder", "groups")},
                "stopped_before_finishing": self.stopping.is_set()})
        return path


# ---------- start up ----------

def child_environment(arguments) -> dict:
    environment = dict(os.environ)
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"):
        environment.pop(name, None)
    if arguments.claude_config_folder:
        environment["CLAUDE_CONFIG_DIR"] = str(arguments.claude_config_folder.expanduser().resolve())
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    return environment


def check_login(claude_command: str, environment: dict) -> str:
    """`claude auth status` in the child environment (no model call). Returns the account facts without the email."""
    try:
        completed = subprocess.run([claude_command, "auth", "status", "--json"], env=environment, capture_output=True,
                                   text=True, timeout=60)
        status = json.loads(completed.stdout)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        raise SystemExit(f"REFUSING: `claude auth status` gave no answer ({type(error).__name__})")
    if not status.get("loggedIn") or status.get("authMethod") != "claude.ai":
        raise SystemExit(f"REFUSING: the children would not be logged in with a Claude subscription (loggedIn "
                         f"{status.get('loggedIn')}, authMethod {status.get('authMethod')})")
    return ", ".join(f"{key} {status.get(key)}" for key in ("authMethod", "apiProvider", "subscriptionType", "planTier"))


def check_inputs(arguments, environment: dict) -> dict:
    """Refuses bad inputs; returns the facts the plan prints."""
    kit_folder = arguments.kit_folder
    if not (kit_folder / "run_my_shares.py").is_file():
        raise SystemExit(f"REFUSING: {kit_folder} has no run_my_shares.py")
    for path in (arguments.starting_treatment_pool_file, arguments.original_pool_file):
        if not path.is_file():
            raise SystemExit(f"REFUSING: {path} does not exist")
    pattern = "replacement_share_manifest_*.json"
    manifest_path, manifest = newest_manifest(arguments.replacement_shares_folder, pattern)
    kit_manifest_path, _ = newest_manifest(kit_folder / "replacement_shares", pattern)
    if manifest_path.name != kit_manifest_path.name or sha256_of_file(manifest_path) != sha256_of_file(kit_manifest_path):
        raise SystemExit(f"REFUSING: the newest replacement manifest of {arguments.replacement_shares_folder} "
                         f"({manifest_path.name}) is not the kit's ({kit_manifest_path.name})")
    for share in manifest["shares"]:
        for folder in (arguments.replacement_shares_folder, kit_folder / "replacement_shares"):
            path = folder / share["share_file"]
            if not path.is_file() or sha256_of_file(path) != share["share_file_sha256"]:
                raise SystemExit(f"REFUSING: {path} is missing or differs from the manifest")
    highest = {}
    for arm, folder, prefix in (("treatment", arguments.starting_lean_flip_shares_folder, "user_lean_flip"),
                                ("control", arguments.starting_lean_flip_control_shares_folder, "user_lean_flip_control")):
        _, lean_manifest = newest_manifest(folder, f"{prefix}_share_manifest_*.json")
        for share in lean_manifest["shares"]:
            path = folder / share["share_file"]
            if not path.is_file() or sha256_of_file(path) != share["share_file_sha256"]:
                raise SystemExit(f"REFUSING: {path} is missing or differs from its manifest")
        highest[arm] = max(share["share_number"] for share in lean_manifest["shares"])
    if highest["treatment"] != highest["control"]:
        raise SystemExit(f"REFUSING: the lean flip arms' highest share numbers differ: {highest}")
    pool_ids = [unique_prompt_id_of(record) for record in read_jsonl(arguments.starting_treatment_pool_file)]
    if len(set(pool_ids)) != len(pool_ids):
        raise SystemExit("REFUSING: the starting treatment pool repeats a unique_prompt_id")
    if not list((arguments.corpus_folder / "held_out_set").glob("held_out_set_*_prompts_*.jsonl")):
        raise SystemExit(f"REFUSING: no held-out set file in {arguments.corpus_folder}/held_out_set")
    for python, modules in ((sys.executable, "sklearn"),
                            (arguments.python_executable, "yaml, dotenv, tenacity, anthropic, claude_agent_sdk")):
        if subprocess.run([python, "-c", f"import {modules}"], env=environment, capture_output=True).returncode != 0:
            raise SystemExit(f"REFUSING: {python} cannot import {modules}")
    return {"manifest": manifest, "lean_flip_highest_share_number": highest["treatment"],
            "starting_pool_prompts": len(pool_ids), "account": check_login(arguments.claude_command, environment)}


def take_run_folder_lock(run_folder: Path) -> Path:
    lock_path = run_folder / LOCK_FILE_NAME
    if lock_path.exists():
        holder = json.loads(lock_path.read_text(encoding="utf-8"))["process_id"]
        try:
            os.kill(holder, 0)
        except ProcessLookupError:
            lock_path.unlink()
        else:
            raise SystemExit(f"REFUSING: supervisor process {holder} is already working on {run_folder}")
    with open(lock_path, "x", encoding="utf-8") as file:
        json.dump({"process_id": os.getpid()}, file)
    return lock_path


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("--kit-folder", "--replacement-shares-folder", "--starting-treatment-pool-file", "--original-pool-file",
                   "--starting-lean-flip-shares-folder", "--starting-lean-flip-control-shares-folder"):
        parser.add_argument(option, type=Path, required=True)
    account = parser.add_mutually_exclusive_group(required=True)
    account.add_argument("--claude-config-folder", type=Path, help="CLAUDE_CONFIG_DIR of every child")
    account.add_argument("--use-default-claude-account", action="store_true", help="CLAUDE_CONFIG_DIR is unset for every child")
    parser.add_argument("--stop-at", type=datetime.fromisoformat, required=True, help="local time, e.g. 2027-01-01T09:00")
    parser.add_argument("--groups", type=parse_groups, help='new run only, e.g. "25,26,27,28;29,30,31,32"')
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--run-folder", type=Path, help="an existing run is continued")
    location.add_argument("--output-parent-folder", type=Path, default=REPOSITORY_ROOT / "data")
    parser.add_argument("--corpus-folder", type=Path, default=DEFAULT_CORPUS_FOLDER, help="holds held_out_set/")
    parser.add_argument("--python-executable", default=sys.executable, help="runs run_my_shares.py")
    parser.add_argument("--claude-command", default="claude")
    parser.add_argument("--maximum-parallel-processes", type=int, default=6)
    parser.add_argument("--maximum-groups-in-progress", type=int, default=3)
    parser.add_argument("--prompts-per-share", type=int, default=200, help="control rewrite shares")
    parser.add_argument("--lean-flip-prompts-per-share", type=int, default=214)
    parser.add_argument("--lean-flip-seed-base", type=int, default=20361000, help="a group's seed is this plus its number")
    parser.add_argument("--hours-needed-to-start-a-group", type=float, default=3)
    parser.add_argument("--minutes-to-wait-after-a-usage-limit", type=float, default=10)
    parser.add_argument("--minimum-free-gigabytes", type=float, default=1.5)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)
    if arguments.stop_at.tzinfo is not None:
        parser.error("--stop-at is local time without a time zone")
    return arguments


def main(argv=None) -> int:
    arguments = parse_arguments(argv)
    run_stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    run_folder = (arguments.run_folder or arguments.output_parent_folder / f"{RUN_FOLDER_PREFIX}{run_stamp}").resolve()
    states = sorted(run_folder.glob("supervisor_state_*.json"))
    if states and not arguments.run_folder:
        raise SystemExit(f"REFUSING: {run_folder} already exists; continue it with --run-folder")
    if not states and not arguments.groups:
        raise SystemExit("REFUSING: a new run needs --groups")
    for name in ("kit_folder", "replacement_shares_folder", "starting_treatment_pool_file", "original_pool_file",
                 "starting_lean_flip_shares_folder", "starting_lean_flip_control_shares_folder", "corpus_folder"):
        setattr(arguments, name, getattr(arguments, name).expanduser().resolve())
    environment = child_environment(arguments)
    facts = check_inputs(arguments, environment)
    manifest_shares = {share["share_number"]: share for share in facts["manifest"]["shares"]}
    state = json.loads(states[-1].read_text(encoding="utf-8")) if states else None
    queue_path = run_folder / QUEUE_FILE_NAME
    queue = json.loads(queue_path.read_text(encoding="utf-8")) if queue_path.exists() else arguments.groups
    try:
        check_queue(queue, set(manifest_shares), state["groups"] if state else {})
    except ValueError as error:
        raise SystemExit(f"REFUSING: {error}")
    print(f"Account of every child: {facts['account']}")
    print(f"Run folder: {run_folder} ({'continuing' if states else 'new'})")
    print(f"Starting treatment pool: {facts['starting_pool_prompts']} prompts; lean flip shares up to number "
          f"{facts['lean_flip_highest_share_number']}")
    print(f"Free disk: {free_gigabytes(run_folder):.2f} GB (nothing new starts below {arguments.minimum_free_gigabytes} GB)")
    print(f"Stop at {arguments.stop_at.isoformat(timespec='minutes')} "
          f"({(arguments.stop_at - datetime.now()).total_seconds() / 3600:.1f} hours from now); no new group with less than "
          f"{arguments.hours_needed_to_start_a_group:g} hours left")
    for entry in queue:
        slots = [manifest_shares.get(share, {}).get("slot_count", 0) for share in entry["replacement_share_numbers"]]
        print(f"Group {entry['group_number']}: replacement shares {entry['replacement_share_numbers']}, {sum(slots)} slots, "
              f"lean flip seed {arguments.lean_flip_seed_base + entry['group_number']}")
    print(f"At most {arguments.maximum_parallel_processes} share processes and {arguments.maximum_groups_in_progress} "
          f"groups at once")
    if arguments.dry_run:
        print("Dry run: inputs checked, nothing written, no model call.")
        return 0

    run_folder.mkdir(parents=True, exist_ok=True)
    lock_path = take_run_folder_lock(run_folder)
    try:
        supervisor = Supervisor(arguments, run_folder, environment)
        if state:
            supervisor.state, supervisor.state_path = state, states[-1]
        else:
            write_json_atomically(queue_path, queue)
            latest = {}
            for arm, source in (("treatment", arguments.starting_lean_flip_shares_folder),
                                ("control", arguments.starting_lean_flip_control_shares_folder)):
                latest[arm] = run_folder / f"starting_lean_flip_{arm}_shares_{run_stamp}"
                shutil.copytree(source, latest[arm], dirs_exist_ok=True)
            starting_pool = run_folder / f"starting_cumulative_treatment_pool_{run_stamp}.jsonl"
            shutil.copy2(arguments.starting_treatment_pool_file, starting_pool)
            supervisor.state = {"run_stamp": run_stamp, "cumulative_treatment_pool_file": str(starting_pool),
                                "latest_lean_flip_treatment_shares_folder": str(latest["treatment"]),
                                "latest_lean_flip_control_shares_folder": str(latest["control"]), "groups": {}}
            supervisor.state_path = run_folder / f"supervisor_state_{run_stamp}.json"
            supervisor.save_state()
        supervisor.log_path = run_folder / f"supervisor_run_log_{supervisor.state['run_stamp']}.log"

        def stop(signal_number, frame):
            supervisor.stopping.set()

        signal.signal(signal.SIGINT, stop)
        signal.signal(signal.SIGTERM, stop)
        caffeinate = shutil.which("caffeinate") if sys.platform == "darwin" else None
        if caffeinate:
            subprocess.Popen([caffeinate, "-i", "-m", "-s", "-w", str(os.getpid())], start_new_session=True)
        supervisor.log(f"supervisor process {os.getpid()} started; account: {facts['account']}; stop at {arguments.stop_at}")
        try:
            supervisor.run(set(manifest_shares))
        except BaseException:
            supervisor.stopping.set()
            raise
        finally:
            supervisor.kill_children()
        summary = supervisor.write_results_summary()
        statuses = {number: group["status"] for number, group in supervisor.state["groups"].items()}
        supervisor.log(f"supervisor finished; groups: {statuses}; summary: {summary}")
        return 1 if "failed" in statuses.values() else 0
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
