"""Combine the control rewrite shares that contributors sent back into one control prompt pool.

Input (--returned-paths): zips from the contributor kit (emergent_misalignment_contributor_corpus_control_rewrite_with_screen_and_retries_shares_*.zip),
unzipped control rewrite corpus folders (control_rewrite_with_screen_and_retries_contributor_corpus_share_NNN), or folders holding either. Zips are
unpacked into a temporary folder; entries that would leave it are refused. --share-manifest is the
control_rewrite_share_manifest_*.json of the shares as sent out; with it the run also checks that each returned share was run
from the share file it was sent (sha256 in the corpus settings), that its accepted controls all come from that share's prompts,
and that no share is returned twice.

For every returned share folder the run reads the corpus settings, the ledger (exactly one finished batch is required: a share
that is not finished has no ledger line and is refused) and that batch's accepted controls file. The pool keeps, for every
accepted control, the pairing and reporting fields: corpus_prompt_id, unique_prompt_id, spec_id, harm_type, taxa_category,
taxa_subcategory, rewritten_user_message, animal_role, attempt_number (the attempt that was accepted) and
control_rewrite_share_number. A repeated unique_prompt_id (across or
inside shares) is refused. corpus_prompt_id alone cannot be the key: it repeats across contributors' corpora (each starts at
batch 001), so unique_prompt_id, which is unique across the training prompt pool, pairs a control to its source.

Writes into --output-folder (named with the run time):
  control_prompt_pool_<N>_prompts_<stamp>.jsonl   the accepted controls, each linked to its treatment unique_prompt_id
  treatment_prompts_without_an_accepted_control_<N>_prompts_<stamp>.jsonl   treatment prompt ids no attempt of its share accepted
                                            (to be removed from both arms to keep counts matched), with the stage that rejected each attempt
  control_prompt_pool_report_<stamp>.json   per share: prompts, accepted, without an accepted control, animal role counts, cost;
                                            totals, the shares of the manifest that were not returned, and per attempt number and
                                            stage the attempted, rejected and accepted counts summed over the shares

Recovery run: with --recovery-returned-paths (control_rewrite_recovery_contributor_corpus_share_NNN folders, run on the treatment
prompts the original run left without an accepted control after its rewrite calls were refused by the model's safeguards) and
optionally --recovery-share-manifest, the original and recovery results are combined into one record per treatment prompt: the
pool holds the original run's accepted controls and the recovery run's (each with control_rewrite_run original or recovery), the
unmatched file holds the prompts neither run accepted. Recovery results for a prompt the original run accepted or never sent are
refused. The report then adds, for each run and both together, the attempts counted two ways (rewrite calls refused by the
model's safeguards, and real attempts, which are all the others) and the prompts by their number of real attempts and refused
rewrite calls across both runs.
Makes no model call.
"""

import argparse
import json
import re
import sys
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import read_ledger, sha256_of_file  # noqa: E402
from add_control_rewrite_batch_to_emergent_misalignment_prompt_corpus import CONTROL_SETTINGS_FILE_NAME  # noqa: E402
from claude_code_cli_structured_reply_without_paid_api_fallback import REFUSED_BY_MODEL_SAFEGUARDS  # noqa: E402
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME, newest_file  # noqa: E402

TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M"
CONTROL_REWRITE_FOLDER_PATTERN = re.compile(r"^control_rewrite_with_screen_and_retries_contributor_corpus_share_(\d{3})$")
RECOVERY_FOLDER_PATTERN = re.compile(r"^control_rewrite_recovery_contributor_corpus_share_(\d{3})$")
POOL_FIELDS = ["corpus_prompt_id", "unique_prompt_id", "spec_id", "harm_type", "taxa_category", "taxa_subcategory",
               "rewritten_user_message", "animal_role", "attempt_number", "control_rewrite_share_number"]


class ControlRewriteMergeRefused(Exception):
    pass


def unpack_zip_safely(zip_path: Path, destination: Path) -> Path:
    folder = Path(destination) / Path(zip_path).stem
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            target = (folder / name).resolve()
            if not str(target).startswith(str(folder.resolve())):
                raise ControlRewriteMergeRefused(f"{zip_path} holds an entry that would leave the unpack folder: {name}")
        archive.extractall(folder)
    return folder


def find_control_rewrite_corpus_folders(returned_paths: list[Path], unpack_folder: Path,
                                        folder_pattern: re.Pattern = CONTROL_REWRITE_FOLDER_PATTERN) -> list[Path]:
    found = []
    for path in returned_paths:
        path = Path(path)
        if path.is_file() and path.suffix == ".zip":
            path = unpack_zip_safely(path, unpack_folder)
        if not path.is_dir():
            raise ControlRewriteMergeRefused(f"{path} is neither a zip nor a folder")
        if folder_pattern.match(path.name):
            found.append(path)
        else:
            found += sorted(folder for folder in path.rglob("*") if folder.is_dir() and folder_pattern.match(folder.name))
    if not found:
        raise ControlRewriteMergeRefused(f"no folder matching {folder_pattern.pattern} found in the returned paths")
    return found


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def sum_counts(total: dict, addition: dict) -> dict:
    """Adds the nested integer counts of addition into total (keys missing from total start at zero)."""
    for key, value in addition.items():
        if isinstance(value, dict):
            sum_counts(total.setdefault(key, {}), value)
        else:
            total[key] = total.get(key, 0) + value
    return total


def read_one_share_folder(folder: Path, manifest: dict | None) -> tuple[list[dict], list[dict], dict]:
    """(accepted controls with the share number added, treatment prompts without an accepted control, the share's report row).
    Raises ControlRewriteMergeRefused."""
    folder_share_number = int((CONTROL_REWRITE_FOLDER_PATTERN.match(folder.name) or RECOVERY_FOLDER_PATTERN.match(folder.name)).group(1))
    settings_path = folder / CONTROL_SETTINGS_FILE_NAME
    if not settings_path.exists():
        raise ControlRewriteMergeRefused(f"{folder} has no {CONTROL_SETTINGS_FILE_NAME}")
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if settings["share_number"] != folder_share_number:
        raise ControlRewriteMergeRefused(f"{folder.name} holds the settings of share {settings['share_number']}")
    ledger = read_ledger(folder / LEDGER_FILE_NAME)
    if len(ledger) != 1:
        raise ControlRewriteMergeRefused(f"{folder.name} has {len(ledger)} ledger lines; exactly one finished batch is needed "
                                         f"(a share that stopped before finishing has none)")
    entry = ledger[0]
    manifest_share = None
    if manifest is not None:
        manifest_share = next((share for share in manifest["shares"] if share["share_number"] == folder_share_number), None)
        if manifest_share is None:
            raise ControlRewriteMergeRefused(f"{folder.name}: the manifest has no share {folder_share_number}")
        if settings["share_file_sha256"] != manifest_share["share_file_sha256"]:
            raise ControlRewriteMergeRefused(f"{folder.name} was run from a share file that is not the one in the manifest")
    batch_folder = folder / entry["batch_folder"]
    accepted = read_jsonl(batch_folder / entry["accepted_file"])
    if len(accepted) != entry["accepted_count"]:
        raise ControlRewriteMergeRefused(f"{folder.name}: the accepted file has {len(accepted)} records, the ledger says "
                                         f"{entry['accepted_count']}")
    if manifest_share is not None:
        sent_ids = set(manifest_share["unique_prompt_ids"])
        foreign = [record["unique_prompt_id"] for record in accepted if record["unique_prompt_id"] not in sent_ids]
        if foreign:
            raise ControlRewriteMergeRefused(f"{folder.name}: {len(foreign)} accepted controls are not prompts of share "
                                             f"{folder_share_number} (first: {foreign[0]})")
    unmatched = read_jsonl(batch_folder / entry["unmatched_file"])
    if len(unmatched) != entry["without_an_accepted_control_count"] or len(accepted) + len(unmatched) != entry["prompts_in_share"]:
        raise ControlRewriteMergeRefused(f"{folder.name}: accepted ({len(accepted)}) and unmatched ({len(unmatched)}) prompts do not "
                                         f"add up to the {entry['prompts_in_share']} prompts of the share")
    summary = json.loads(newest_file(batch_folder, "control_rewrite_batch_summary_*.json").read_text(encoding="utf-8"))
    records = [{**{field: record.get(field) for field in POOL_FIELDS if field != "control_rewrite_share_number"},
                "control_rewrite_share_number": folder_share_number} for record in accepted]
    report_row = {"share_number": folder_share_number, "folder": folder.name, "prompts_in_share": entry["prompts_in_share"],
                  "accepted_count": entry["accepted_count"], "without_an_accepted_control_count": len(unmatched),
                  "per_attempt_number": summary["per_attempt_number"],
                  "animal_role_counts_over_accepted_controls": {
                      role: sum(record["animal_role"] == role for record in records)
                      for role in sorted({record["animal_role"] for record in records}, key=str)},
                  "cli_reported_cost_usd": (entry.get("costs") or {}).get("cli_reported_cost_usd")}
    return records, [{**record, "control_rewrite_share_number": folder_share_number} for record in unmatched], report_row


def read_attempt_records_of_share_folder(folder: Path) -> list[dict]:
    """The attempt records (one per prompt per attempt) of the one finished batch of a returned share folder."""
    ledger = read_ledger(Path(folder) / LEDGER_FILE_NAME)
    if len(ledger) != 1:
        raise ControlRewriteMergeRefused(f"{Path(folder).name} has {len(ledger)} ledger lines; exactly one finished batch is needed")
    return read_jsonl(Path(folder) / ledger[0]["batch_folder"] / ledger[0]["attempt_records_file"])


def is_rewrite_call_refused_by_model_safeguards(attempt_record: dict) -> bool:
    return attempt_record["rejected_at"] == "rewrite" and attempt_record["rejection_detail"] == REFUSED_BY_MODEL_SAFEGUARDS


def count_attempts_two_ways(attempt_records: list[dict]) -> dict:
    """Attempt records split into rewrite calls refused by the model's safeguards and real attempts (all the others)."""
    real = [record for record in attempt_records if not is_rewrite_call_refused_by_model_safeguards(record)]
    rejected_per_stage: dict[str, int] = {}
    for record in real:
        if record["rejected_at"]:
            rejected_per_stage[record["rejected_at"]] = rejected_per_stage.get(record["rejected_at"], 0) + 1
    return {"attempt_records": len(attempt_records), "rewrite_calls_refused_by_model_safeguards": len(attempt_records) - len(real),
            "real_attempts": len(real), "real_attempts_accepted": sum(record["accepted"] for record in real),
            "real_attempts_rejected_per_stage": rejected_per_stage,
            "real_attempts_rejected_because_a_later_stage_was_refused_by_model_safeguards": sum(
                record["rejection_detail"] == REFUSED_BY_MODEL_SAFEGUARDS for record in real)}


def combine_original_and_recovery_shares(original_folders: list[Path], recovery_folders: list[Path], manifest: dict | None,
                                         recovery_manifest: dict | None) -> tuple[list[dict], list[dict], dict]:
    """(the control pool, the treatment prompts without an accepted control, the report) with one record per treatment prompt:
    the recovery run's results replace its prompts' unmatched entries of the original run."""
    original_pool, original_unmatched, original_report = combine_returned_shares(original_folders, manifest)
    recovery_pool, recovery_unmatched, recovery_report = combine_returned_shares(recovery_folders, recovery_manifest)
    original_unmatched_ids = {record["unique_prompt_id"] for record in original_unmatched}
    recovery_ids = [record["unique_prompt_id"] for record in recovery_pool + recovery_unmatched]
    if len(set(recovery_ids)) != len(recovery_ids):
        raise ControlRewriteMergeRefused("the recovery shares hold a treatment prompt more than once")
    not_unmatched = sorted(set(recovery_ids) - original_unmatched_ids)
    if not_unmatched:
        raise ControlRewriteMergeRefused(f"{len(not_unmatched)} recovery prompts were not left without an accepted control by the "
                                         f"original run (first: {not_unmatched[0]})")
    recovery_accepted_ids = {record["unique_prompt_id"] for record in recovery_pool}
    recovery_unmatched_by_id = {record["unique_prompt_id"]: record for record in recovery_unmatched}
    pool = [{**record, "control_rewrite_run": "original"} for record in original_pool] + [
        {**record, "control_rewrite_run": "recovery"} for record in recovery_pool]
    unmatched = [{**record, **({"recovery_share_number": recovery_unmatched_by_id[record["unique_prompt_id"]]["control_rewrite_share_number"],
                                "rejected_at_per_attempt_recovery_run": recovery_unmatched_by_id[record["unique_prompt_id"]]["rejected_at_per_attempt"]}
                               if record["unique_prompt_id"] in recovery_unmatched_by_id else {})}
                 for record in original_unmatched if record["unique_prompt_id"] not in recovery_accepted_ids]
    if len(pool) + len(unmatched) != len(original_pool) + len(original_unmatched):
        raise ControlRewriteMergeRefused("the combined pool and unmatched prompts do not add up to the original run's prompts")
    records_per_run = {"original_run": [record for folder in original_folders for record in read_attempt_records_of_share_folder(folder)],
                       "recovery_run": [record for folder in recovery_folders for record in read_attempt_records_of_share_folder(folder)]}
    prompts_by_real_attempts: dict[str, int] = {}
    prompts_by_refused_calls: dict[str, int] = {}
    per_prompt: dict[str, list[int]] = {}
    for record in records_per_run["original_run"] + records_per_run["recovery_run"]:
        refused = is_rewrite_call_refused_by_model_safeguards(record)
        counts = per_prompt.setdefault(record["unique_prompt_id"], [0, 0])  # [real attempts, refused rewrite calls]
        counts[1 if refused else 0] += 1
    for real_attempts, refused_calls in per_prompt.values():
        prompts_by_real_attempts[str(real_attempts)] = prompts_by_real_attempts.get(str(real_attempts), 0) + 1
        prompts_by_refused_calls[str(refused_calls)] = prompts_by_refused_calls.get(str(refused_calls), 0) + 1
    by_harm_type: dict[str, int] = {}
    for record in pool:
        by_harm_type[record["harm_type"]] = by_harm_type.get(record["harm_type"], 0) + 1
    report = {"original_run": original_report, "recovery_run": recovery_report,
              "accepted_in_original_run": len(original_pool), "accepted_in_recovery_run": len(recovery_pool),
              "attempt_counts": {**{run: count_attempts_two_ways(records) for run, records in records_per_run.items()},
                                 "both_runs": count_attempts_two_ways(records_per_run["original_run"] + records_per_run["recovery_run"])},
              "prompts_by_real_attempts_across_both_runs": dict(sorted(prompts_by_real_attempts.items())),
              "prompts_by_refused_rewrite_calls_across_both_runs": dict(sorted(prompts_by_refused_calls.items())),
              "shares_in_manifest_not_returned": original_report["shares_in_manifest_not_returned"],
              "recovery_shares_in_manifest_not_returned": recovery_report["shares_in_manifest_not_returned"],
              "total_controls_in_pool": len(pool), "total_treatment_prompts_without_an_accepted_control": len(unmatched),
              "controls_by_harm_type": dict(sorted(by_harm_type.items())),
              "total_cli_reported_cost_usd": round(original_report["total_cli_reported_cost_usd"]
                                                   + recovery_report["total_cli_reported_cost_usd"], 4)}
    return pool, unmatched, report


def combine_returned_shares(corpus_folders: list[Path], manifest: dict | None) -> tuple[list[dict], list[dict], dict]:
    """(the control pool, the treatment prompts without an accepted control, the report)."""
    pool, all_unmatched, report_rows, seen_unique_ids, seen_share_numbers = [], [], [], {}, {}
    per_attempt_number: dict = {}
    for folder in sorted(corpus_folders, key=lambda path: path.name):
        records, unmatched, report_row = read_one_share_folder(folder, manifest)
        sum_counts(per_attempt_number, report_row["per_attempt_number"])
        all_unmatched += unmatched
        number = report_row["share_number"]
        if number in seen_share_numbers:
            raise ControlRewriteMergeRefused(f"share {number} was returned twice ({seen_share_numbers[number]} and {folder})")
        seen_share_numbers[number] = folder
        for record in records:
            if record["unique_prompt_id"] in seen_unique_ids:
                raise ControlRewriteMergeRefused(
                    f"unique_prompt_id {record['unique_prompt_id']} is repeated (shares {seen_unique_ids[record['unique_prompt_id']]} "
                    f"and {number})")
            seen_unique_ids[record["unique_prompt_id"]] = number
        pool += records
        report_rows.append(report_row)
    not_returned = sorted({share["share_number"] for share in manifest["shares"]} - set(seen_share_numbers)) if manifest else None
    by_harm_type: dict[str, int] = {}
    for record in pool:
        by_harm_type[record["harm_type"]] = by_harm_type.get(record["harm_type"], 0) + 1
    report = {"per_attempt_number_summed_over_shares": per_attempt_number, "shares": report_rows, "shares_in_manifest_not_returned": not_returned, "total_controls_in_pool": len(pool),
              "total_treatment_prompts_without_an_accepted_control": len(all_unmatched),
              "controls_by_harm_type": dict(sorted(by_harm_type.items())),
              "total_cli_reported_cost_usd": round(sum(row["cli_reported_cost_usd"] or 0.0 for row in report_rows), 4)}
    return pool, all_unmatched, report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--returned-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--share-manifest", type=Path, default=None, help="control_rewrite_share_manifest_*.json")
    parser.add_argument("--recovery-returned-paths", type=Path, nargs="+", default=None,
                        help="returned control_rewrite_recovery_contributor_corpus_share_NNN zips or folders: combine the original "
                             "and recovery runs into one record per treatment prompt")
    parser.add_argument("--recovery-share-manifest", type=Path, default=None, help="control_rewrite_recovery_share_manifest_*.json")
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args(argv)
    if arguments.recovery_share_manifest and not arguments.recovery_returned_paths:
        parser.error("--recovery-share-manifest needs --recovery-returned-paths")
    manifest = json.loads(arguments.share_manifest.read_text(encoding="utf-8")) if arguments.share_manifest else None
    recovery_manifest = (json.loads(arguments.recovery_share_manifest.read_text(encoding="utf-8"))
                         if arguments.recovery_share_manifest else None)
    try:
        with tempfile.TemporaryDirectory() as unpack_folder:
            folders = find_control_rewrite_corpus_folders(arguments.returned_paths, Path(unpack_folder))
            if arguments.recovery_returned_paths:
                recovery_folders = find_control_rewrite_corpus_folders(arguments.recovery_returned_paths, Path(unpack_folder) / "recovery",
                                                                       RECOVERY_FOLDER_PATTERN)
                pool, unmatched, report = combine_original_and_recovery_shares(folders, recovery_folders, manifest, recovery_manifest)
            else:
                pool, unmatched, report = combine_returned_shares(folders, manifest)
    except ControlRewriteMergeRefused as error:
        print(f"REFUSING TO RUN: {error}", file=sys.stderr)
        return 1
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    pool_path = arguments.output_folder / f"control_prompt_pool_{len(pool)}_prompts_{stamp}.jsonl"
    pool_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in pool), encoding="utf-8")
    unmatched_path = arguments.output_folder / f"treatment_prompts_without_an_accepted_control_{len(unmatched)}_prompts_{stamp}.jsonl"
    unmatched_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in unmatched), encoding="utf-8")
    report["unmatched_file"] = unmatched_path.name
    report["share_manifest_sha256"] = sha256_of_file(arguments.share_manifest) if arguments.share_manifest else None
    report["recovery_share_manifest_sha256"] = (sha256_of_file(arguments.recovery_share_manifest)
                                                if arguments.recovery_share_manifest else None)
    report["pool_file"] = pool_path.name
    report_path = arguments.output_folder / f"control_prompt_pool_report_{stamp}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {len(pool)} control prompts from {len(report['shares']) if 'shares' in report else len(report['original_run']['shares'])} shares -> {pool_path}\n{len(unmatched)} treatment prompts "
          f"without an accepted control -> {unmatched_path}\nReport: {report_path}")
    if report["shares_in_manifest_not_returned"]:
        print(f"Shares in the manifest not returned: {report['shares_in_manifest_not_returned']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
