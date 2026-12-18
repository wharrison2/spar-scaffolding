"""Build recovery shares for the treatment prompts whose rewrite calls the model's safeguards refused in a control rewrite run.

Input (--returned-paths): the returned control rewrite share corpora (control_rewrite_with_screen_and_retries_contributor_corpus_share_NNN
folders, zips of them, or folders holding either), each with exactly one finished batch. Each prompt of a share's file that has no
accepted control and at least one rewrite attempt recorded as refused_by_model_safeguards is selected. Its attempts that were not
refused are real attempts; it gets maximum_control_rewrite_attempts = --target-attempts-per-prompt (default 3) minus its real
attempts, so a recovery run gives it only the attempts the refusals took from it. A prompt left with no attempts is skipped.

Output (a new folder per run): data/emergent_misalignment_<name prefix>_contributor_shares_<stamp>/ with the shares (400 prompts
each by default, consecutive in share and file order), their manifest and the selection file they were cut from, all named like
the splitter's (split_training_prompt_pool_into_control_rewrite_contributor_shares.py, whose writer this uses). A share record keeps
the splitter's fields and adds maximum_control_rewrite_attempts, earlier_control_rewrite_attempts_not_refused,
earlier_control_rewrite_attempts_refused and earlier_control_rewrite_share_number. Makes no model call. --dry-run prints the counts
and writes nothing.
"""

import argparse
import json
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from combine_returned_control_rewrite_shares_into_one_control_prompt_pool import (  # noqa: E402
    ControlRewriteMergeRefused, find_control_rewrite_corpus_folders, is_rewrite_call_refused_by_model_safeguards, read_jsonl)
from add_batch_to_emergent_misalignment_prompt_corpus import read_ledger  # noqa: E402
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME  # noqa: E402
from split_training_prompt_pool_into_control_rewrite_contributor_shares import (  # noqa: E402
    DEFAULT_OUTPUT_PARENT, SHARE_RECORD_FIELDS, TIMESTAMP_FORMAT, split_into_shares, write_shares_and_manifest)

DEFAULT_NAME_PREFIX = "control_rewrite_recovery"
DEFAULT_PROMPTS_PER_SHARE = 400
DEFAULT_TARGET_ATTEMPTS_PER_PROMPT = 3
RECOVERY_RECORD_FIELDS = [*SHARE_RECORD_FIELDS, "maximum_control_rewrite_attempts", "earlier_control_rewrite_attempts_not_refused",
                          "earlier_control_rewrite_attempts_refused", "earlier_control_rewrite_share_number"]


def recovery_records_of_share_folder(folder: Path, target_attempts_per_prompt: int) -> tuple[list[dict], int]:
    """(the recovery share records of one returned share folder, its prompts without an accepted control)."""
    settings = json.loads((Path(folder) / "control_rewrite_corpus_settings_share_file_and_share_number.json").read_text(encoding="utf-8"))
    ledger = read_ledger(Path(folder) / LEDGER_FILE_NAME)
    if len(ledger) != 1:
        raise ControlRewriteMergeRefused(f"{Path(folder).name} has {len(ledger)} ledger lines; exactly one finished batch is needed")
    entry = ledger[0]
    batch_folder = Path(folder) / entry["batch_folder"]
    unmatched_ids = {record["unique_prompt_id"] for record in read_jsonl(batch_folder / entry["unmatched_file"])}
    attempts = read_jsonl(batch_folder / entry["attempt_records_file"])
    refused = Counter(r["unique_prompt_id"] for r in attempts if is_rewrite_call_refused_by_model_safeguards(r))
    not_refused = Counter(r["unique_prompt_id"] for r in attempts if not is_rewrite_call_refused_by_model_safeguards(r))
    records = []
    for share_record in read_jsonl(Path(folder) / settings["share_file"]):
        identifier = share_record["unique_prompt_id"]
        attempts_left = target_attempts_per_prompt - not_refused[identifier]
        if identifier in unmatched_ids and refused[identifier] and attempts_left >= 1:
            records.append({**{field: share_record[field] for field in SHARE_RECORD_FIELDS},
                            "maximum_control_rewrite_attempts": attempts_left,
                            "earlier_control_rewrite_attempts_not_refused": not_refused[identifier],
                            "earlier_control_rewrite_attempts_refused": refused[identifier],
                            "earlier_control_rewrite_share_number": settings["share_number"]})
    return records, len(unmatched_ids)


def select_recovery_records(returned_paths: list[Path], target_attempts_per_prompt: int) -> tuple[list[dict], dict]:
    """(the recovery records in share order, the counts for the manifest). Raises ControlRewriteMergeRefused."""
    records, prompts_without_an_accepted_control, share_folders = [], 0, []
    with tempfile.TemporaryDirectory() as unpack_folder:
        for folder in sorted(find_control_rewrite_corpus_folders(returned_paths, Path(unpack_folder)), key=lambda path: path.name):
            share_records, unmatched = recovery_records_of_share_folder(folder, target_attempts_per_prompt)
            records += share_records
            prompts_without_an_accepted_control += unmatched
            share_folders.append(folder.name)
    if len({record["unique_prompt_id"] for record in records}) != len(records):
        raise ControlRewriteMergeRefused("a treatment prompt is in more than one returned share")
    return records, {
        "returned_share_folders": share_folders, "target_attempts_per_prompt": target_attempts_per_prompt,
        "prompts_without_an_accepted_control_in_returned_shares": prompts_without_an_accepted_control,
        "prompts_selected_for_recovery": len(records),
        "prompts_selected_by_maximum_control_rewrite_attempts": dict(sorted(Counter(
            str(record["maximum_control_rewrite_attempts"]) for record in records).items(), reverse=True))}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--returned-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--target-attempts-per-prompt", type=int, default=DEFAULT_TARGET_ATTEMPTS_PER_PROMPT)
    parser.add_argument("--prompts-per-share", type=int, default=DEFAULT_PROMPTS_PER_SHARE)
    parser.add_argument("--name-prefix", default=DEFAULT_NAME_PREFIX, help="starts the share, manifest and output folder names")
    parser.add_argument("--output-parent-folder", type=Path, default=DEFAULT_OUTPUT_PARENT)
    parser.add_argument("--dry-run", action="store_true", help="print the counts; write nothing")
    arguments = parser.parse_args(argv)
    try:
        records, counts = select_recovery_records(arguments.returned_paths, arguments.target_attempts_per_prompt)
    except ControlRewriteMergeRefused as error:
        print(f"REFUSING TO RUN: {error}", file=sys.stderr)
        return 1
    shares = split_into_shares(records, arguments.prompts_per_share)
    print(f"{counts['prompts_selected_for_recovery']} of {counts['prompts_without_an_accepted_control_in_returned_shares']} prompts "
          f"without an accepted control selected, by attempts left {counts['prompts_selected_by_maximum_control_rewrite_attempts']}"
          f" -> {len(shares)} shares; sizes {[len(share) for share in shares]}")
    if arguments.dry_run:
        print("Dry run: nothing written.")
        return 0
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    output_folder = arguments.output_parent_folder / f"emergent_misalignment_{arguments.name_prefix}_contributor_shares_{stamp}"
    output_folder.mkdir(parents=True)
    selection_file = output_folder / f"{arguments.name_prefix}_selected_treatment_prompts_{len(records)}_prompts_{stamp}.jsonl"
    selection_file.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    manifest_path = write_shares_and_manifest(output_folder, shares, counts, selection_file, arguments.prompts_per_share, None, stamp,
                                              arguments.name_prefix, RECOVERY_RECORD_FIELDS)
    print(f"Wrote {len(shares)} share files and {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
