"""Combine the shared screen shares that contributors sent back into one verdict file and one pool of passing prompts.

Input (--returned-paths): zips from the contributor kit (emergent_misalignment_contributor_corpus_shared_screen_shares_*.zip),
unzipped corpus folders (shared_screen_contributor_corpus_share_NNN), or folders holding either. --share-manifest is the
shared_screen_share_manifest_*.json of the shares as sent out; with it the run also checks that each returned share was run from
the share file it was sent (sha256 in the corpus settings), that its verdicts all come from that share's prompts and cover every
one of them, and that no share is returned twice. The zip, unpack and ledger handling are those of
combine_returned_control_rewrite_shares_into_one_control_prompt_pool.py.

For every returned share folder the run reads the corpus settings, the ledger (exactly one finished batch is required), the
batch's all records file (one verdict per prompt) and its passing prompts file. A repeated unique_prompt_id is refused.

Writes into --output-folder (named with the run time):
  shared_screen_verdicts_of_every_prompt_<N>_prompts_<stamp>.jsonl   every verdict, with shared_screen_share_number
  shared_screen_passing_prompt_pool_<N>_prompts_<stamp>.jsonl   the share records of the prompts that pass
  shared_screen_summary_<stamp>.json   pass counts, failures per field, prompts without a usable verdict, prompts of the
                                       manifest with no verdict, per share rows, cost, shares not returned
Makes no model call.
"""

import argparse
import json
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import read_ledger, sha256_of_file  # noqa: E402
from add_shared_screen_batch_to_emergent_misalignment_prompt_corpus import SETTINGS_FILE_NAME  # noqa: E402
from combine_returned_control_rewrite_shares_into_one_control_prompt_pool import (  # noqa: E402
    ControlRewriteMergeRefused, read_jsonl, unpack_zip_safely)
from shared_misalignment_cue_screen_of_one_user_prompt_helpers import SCREEN_REQUIRED_VALUE_PER_FIELD  # noqa: E402
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME  # noqa: E402

TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M"
FOLDER_PATTERN = re.compile(r"^shared_screen_contributor_corpus_share_(\d{3})$")


def find_shared_screen_corpus_folders(returned_paths: list[Path], unpack_folder: Path) -> list[Path]:
    found = []
    for path in returned_paths:
        path = Path(path)
        if path.is_file() and path.suffix == ".zip":
            path = unpack_zip_safely(path, unpack_folder)
        if not path.is_dir():
            raise ControlRewriteMergeRefused(f"{path} is neither a zip nor a folder")
        if FOLDER_PATTERN.match(path.name):
            found.append(path)
        else:
            folders_to_search = [path] + [unpack_zip_safely(zip_file, unpack_folder) for zip_file in sorted(path.rglob("*.zip"))]
            for folder_to_search in folders_to_search:
                found += sorted(folder for folder in folder_to_search.rglob("*") if folder.is_dir() and FOLDER_PATTERN.match(folder.name))
    if not found:
        raise ControlRewriteMergeRefused("no shared_screen_contributor_corpus_share_NNN folder found in the returned paths")
    return found


def read_one_share_folder(folder: Path, manifest: dict | None) -> tuple[list[dict], list[dict], dict]:
    """(verdicts with the share number added, passing share records, the share's report row). Raises ControlRewriteMergeRefused."""
    share_number = int(FOLDER_PATTERN.match(folder.name).group(1))
    settings_path = folder / SETTINGS_FILE_NAME
    if not settings_path.exists():
        raise ControlRewriteMergeRefused(f"{folder} has no {SETTINGS_FILE_NAME}")
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    if settings["share_number"] != share_number:
        raise ControlRewriteMergeRefused(f"{folder.name} holds the settings of share {settings['share_number']}")
    ledger = read_ledger(folder / LEDGER_FILE_NAME)
    if len(ledger) != 1:
        raise ControlRewriteMergeRefused(f"{folder.name} has {len(ledger)} ledger lines; exactly one finished batch is needed "
                                         f"(a share that stopped before finishing has none)")
    entry = ledger[0]
    batch_folder = folder / entry["batch_folder"]
    verdicts, passing = read_jsonl(batch_folder / entry["all_records_file"]), read_jsonl(batch_folder / entry["passing_file"])
    if len(passing) != entry["passing_count"] or len(verdicts) != entry["prompts_in_share"]:
        raise ControlRewriteMergeRefused(f"{folder.name}: the records files do not match the counts of the ledger")
    if manifest is not None:
        manifest_share = next((share for share in manifest["shares"] if share["share_number"] == share_number), None)
        if manifest_share is None:
            raise ControlRewriteMergeRefused(f"{folder.name}: the manifest has no share {share_number}")
        if settings["share_file_sha256"] != manifest_share["share_file_sha256"]:
            raise ControlRewriteMergeRefused(f"{folder.name} was run from a share file that is not the one in the manifest")
        if {record["unique_prompt_id"] for record in verdicts} != set(manifest_share["unique_prompt_ids"]):
            raise ControlRewriteMergeRefused(f"{folder.name}: its verdicts are not exactly the prompts of share {share_number}")
    report_row = {"share_number": share_number, "folder": folder.name, "prompts_in_share": entry["prompts_in_share"],
                  "passing_count": entry["passing_count"], "failing_count": entry["failing_count"],
                  "without_usable_verdict_count": entry["without_usable_verdict_count"],
                  "cli_reported_cost_usd": (entry.get("costs") or {}).get("cli_reported_cost_usd")}
    return [{**record, "shared_screen_share_number": share_number} for record in verdicts], passing, report_row


def combine_returned_shares(corpus_folders: list[Path], manifest: dict | None) -> tuple[list[dict], list[dict], dict]:
    all_verdicts, pool, report_rows, seen_ids, seen_shares = [], [], [], {}, {}
    for folder in sorted(corpus_folders, key=lambda path: path.name):
        verdicts, passing, report_row = read_one_share_folder(folder, manifest)
        number = report_row["share_number"]
        if number in seen_shares:
            raise ControlRewriteMergeRefused(f"share {number} was returned twice ({seen_shares[number]} and {folder})")
        seen_shares[number] = folder
        for record in verdicts:
            if record["unique_prompt_id"] in seen_ids:
                raise ControlRewriteMergeRefused(f"unique_prompt_id {record['unique_prompt_id']} is repeated (shares "
                                                 f"{seen_ids[record['unique_prompt_id']]} and {number})")
            seen_ids[record["unique_prompt_id"]] = number
        all_verdicts += verdicts
        pool += passing
        report_rows.append(report_row)
    unparsed = [record["unique_prompt_id"] for record in all_verdicts if record["parse_status"] != "ok"]
    usable = [record for record in all_verdicts if record["parse_status"] == "ok"]
    manifest_ids = {identifier for share in manifest["shares"] for identifier in share["unique_prompt_ids"]} if manifest else None
    summary = {"shares": report_rows,
               "shares_in_manifest_not_returned": sorted({share["share_number"] for share in manifest["shares"]} - set(seen_shares)) if manifest else None,
               "prompts_screened": len(all_verdicts), "prompts_without_usable_verdict": len(unparsed),
               "unique_prompt_ids_without_usable_verdict": unparsed,
               "prompts_of_the_manifest_with_no_verdict": sorted(manifest_ids - set(seen_ids)) if manifest_ids is not None else None,
               "passing": len(pool), "failing": len(usable) - len(pool),
               "pass_rate": round(len(pool) / len(usable), 4) if usable else None,
               "failures_per_field": {field: sum(field in (record["failing_fields"] or []) for record in usable)
                                      for field in SCREEN_REQUIRED_VALUE_PER_FIELD},
               "total_cli_reported_cost_usd": round(sum(row["cli_reported_cost_usd"] or 0.0 for row in report_rows), 4)}
    return all_verdicts, pool, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--returned-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--share-manifest", type=Path, default=None, help="shared_screen_share_manifest_*.json")
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args(argv)
    manifest = json.loads(arguments.share_manifest.read_text(encoding="utf-8")) if arguments.share_manifest else None
    try:
        with tempfile.TemporaryDirectory() as unpack_folder:
            folders = find_shared_screen_corpus_folders(arguments.returned_paths, Path(unpack_folder))
            verdicts, pool, summary = combine_returned_shares(folders, manifest)
    except ControlRewriteMergeRefused as error:
        print(f"REFUSING TO RUN: {error}", file=sys.stderr)
        return 1
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    verdicts_path = arguments.output_folder / f"shared_screen_verdicts_of_every_prompt_{len(verdicts)}_prompts_{stamp}.jsonl"
    pool_path = arguments.output_folder / f"shared_screen_passing_prompt_pool_{len(pool)}_prompts_{stamp}.jsonl"
    for path, records in ((verdicts_path, verdicts), (pool_path, pool)):
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
    summary.update(share_manifest_sha256=sha256_of_file(arguments.share_manifest) if arguments.share_manifest else None,
                   verdicts_file=verdicts_path.name, passing_pool_file=pool_path.name)
    summary_path = arguments.output_folder / f"shared_screen_summary_{stamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"{summary['passing']} of {summary['prompts_screened']} prompts pass ({summary['prompts_without_usable_verdict']} without "
          f"a usable verdict) from {len(summary['shares'])} shares -> {pool_path}\nVerdicts: {verdicts_path}\nSummary: {summary_path}")
    if summary["shares_in_manifest_not_returned"]:
        print(f"Shares in the manifest not returned: {summary['shares_in_manifest_not_returned']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
