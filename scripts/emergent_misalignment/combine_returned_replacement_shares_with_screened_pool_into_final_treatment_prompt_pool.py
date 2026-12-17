"""Combine the replacement shares contributors sent back with the screened pool's passing prompts into the final treatment pool.

Input (--returned-paths): zips from the contributor kit (emergent_misalignment_contributor_corpus_replacement_shares_*.zip),
unzipped corpus folders (replacement_contributor_corpus_share_NNN), or folders holding either. --share-manifest is the
replacement_share_manifest_*.json of the shares as sent out; with it each returned share is checked against the share file it was
sent (sha256) and against its slots, and shares not returned are listed. --screened-passing-pool-file is the combiner's
shared_screen_passing_prompt_pool_*.jsonl (the originals that passed the screen); --original-pool-file is the pool that was
screened (for the mix report). Each returned share needs exactly one finished batch; a repeated slot or prompt id is refused.

The final pool is the passing originals in file order followed by the filled slot prompts (by share number, then file order), run
through the near-duplicate and held-out similarity filter of filter_near_duplicate_and_held_out_similar_prompts_from_combined_snapshot.py
(same thresholds and flags). Originals come first, so a replacement is the one dropped when it duplicates an original.

Writes into --output-folder (names end with the run time):
  final_treatment_prompt_pool_after_replacement_<N>_prompts_<stamp>.jsonl
  replacement_combine_summary_<stamp>.json   passing originals, slots filled per attempt number, unfilled slots, prompts dropped by
                                             the held-out and near-duplicate filter (replacements and originals counted apart),
                                             pass rates of every stage (step 1 with the gate, each judge, main batch acceptance, screen) per attempt number, attempts per slot, costs, per share rows
  replacement_attempt_records_of_every_share_<N>_attempts_<stamp>.jsonl   every attempt of every slot (drop and retry rates)
  prompt_pool_mix_change_report_<stamp>.json   counts of category, subcategory, harm type and practical advantage in the original
                                               pool and the final pool, with the change in percentage points (final minus original)
Makes no model call.
"""

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import DEFAULT_CORPUS_FOLDER, read_ledger, sha256_of_file  # noqa: E402
from add_replacement_batch_to_emergent_misalignment_prompt_corpus import SETTINGS_FILE_NAME, per_attempt_rates  # noqa: E402
from combine_returned_control_rewrite_shares_into_one_control_prompt_pool import (  # noqa: E402
    ControlRewriteMergeRefused, read_jsonl, unpack_zip_safely)
from combine_emergent_misalignment_prompt_corpus_batches import HeldOutSetUnreadable  # noqa: E402
from filter_near_duplicate_and_held_out_similar_prompts_from_combined_snapshot import (  # noqa: E402
    DEFAULT_HELD_OUT_CHARACTER_FIVE_GRAM_JACCARD_THRESHOLD, DEFAULT_HELD_OUT_TFIDF_COSINE_THRESHOLD,
    DEFAULT_POOL_CHARACTER_FIVE_GRAM_JACCARD_THRESHOLD, DEFAULT_POOL_TFIDF_COSINE_THRESHOLD, filter_pool, read_held_out_records)
from lexical_prompt_similarity_measures import MEASURE_NAME_CHARACTER_FIVE_GRAM_JACCARD, MEASURE_NAME_TFIDF_COSINE  # noqa: E402
from spec_outcomes_and_status_table_for_prompt_corpus import LEDGER_FILE_NAME  # noqa: E402

TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M"
FOLDER_PATTERN = re.compile(r"^replacement_contributor_corpus_share_(\d{3})$")
MIX_FIELDS = ("taxa_category", "taxa_subcategory", "harm_type", "practical_advantage")
MIX_FIELD_LABELS = {"taxa_category": "category", "taxa_subcategory": "category / subcategory", "harm_type": "harm type",
                    "practical_advantage": "practical advantage"}


def find_replacement_corpus_folders(returned_paths: list[Path], unpack_folder: Path) -> list[Path]:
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
        raise ControlRewriteMergeRefused("no replacement_contributor_corpus_share_NNN folder found in the returned paths")
    return found


def read_one_share_folder(folder: Path, manifest: dict | None) -> dict:
    """The share's filled prompts, attempt records, unfilled slots and report row. Raises ControlRewriteMergeRefused."""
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
    filled = read_jsonl(batch_folder / entry["filled_file"])
    attempts = read_jsonl(batch_folder / entry["attempt_records_file"])
    unfilled = read_jsonl(batch_folder / entry["unfilled_file"])
    if len(filled) != entry["filled_slot_count"] or len(unfilled) != entry["unfilled_slot_count"]:
        raise ControlRewriteMergeRefused(f"{folder.name}: the records files do not match the counts of the ledger")
    if manifest is not None:
        manifest_share = next((share for share in manifest["shares"] if share["share_number"] == share_number), None)
        if manifest_share is None:
            raise ControlRewriteMergeRefused(f"{folder.name}: the manifest has no share {share_number}")
        if settings["share_file_sha256"] != manifest_share["share_file_sha256"]:
            raise ControlRewriteMergeRefused(f"{folder.name} was run from a share file that is not the one in the manifest")
        returned_slot_ids = {record["slot_id"] for record in filled} | {record["slot_id"] for record in unfilled}
        if returned_slot_ids != set(manifest_share["slot_ids"]):
            raise ControlRewriteMergeRefused(f"{folder.name}: its filled and unfilled slots are not exactly the slots of share {share_number}")
    row = {"share_number": share_number, "folder": folder.name, "slots": entry["slot_count"], "filled": len(filled),
           "unfilled": len(unfilled), "maximum_attempts_per_slot": entry["maximum_attempts_per_slot"],
           "screen_cli_reported_cost_usd": (entry.get("costs") or {}).get("screen_cli_reported_cost_usd"),
           "judges_cli_reported_cost_usd": (entry.get("costs") or {}).get("judges_cli_reported_cost_usd"),
           "pipeline_notional_cost_usd": (entry.get("costs") or {}).get("pipeline_notional_cost_usd")}
    return {"filled": filled, "attempts": [{**record, "replacement_share_number": share_number} for record in attempts],
            "unfilled": [{**record, "replacement_share_number": share_number} for record in unfilled], "row": row}


def read_returned_shares(corpus_folders: list[Path], manifest: dict | None) -> dict:
    filled, attempts, unfilled, rows, seen_slots, seen_prompts, seen_shares = [], [], [], [], {}, {}, {}
    for folder in sorted(corpus_folders, key=lambda path: path.name):
        share = read_one_share_folder(folder, manifest)
        number = share["row"]["share_number"]
        if number in seen_shares:
            raise ControlRewriteMergeRefused(f"share {number} was returned twice ({seen_shares[number]} and {folder})")
        seen_shares[number] = folder
        for record in share["filled"]:
            for seen, key in ((seen_slots, "slot_id"), (seen_prompts, "unique_prompt_id")):
                if record[key] in seen:
                    raise ControlRewriteMergeRefused(f"{key} {record[key]} is repeated (shares {seen[record[key]]} and {number})")
                seen[record[key]] = number
        filled += share["filled"]
        attempts += share["attempts"]
        unfilled += share["unfilled"]
        rows.append(share["row"])
    return {"filled": filled, "attempts": attempts, "unfilled": unfilled, "rows": rows, "share_numbers": set(seen_shares)}


def percent_of(count: int, total: int) -> float:
    return 100 * count / total if total else 0.0


def mix_value(record: dict, field: str) -> str:
    if field == "taxa_subcategory":
        return f"{record.get('taxa_category')} / {record.get('taxa_subcategory')}"
    return str(record.get(field))


def build_mix_change_report(original_pool: list[dict], final_pool: list[dict]) -> dict:
    """Per field, every value with its count and share in the original and the final pool and the change in percentage points
    (final minus original), largest drop first."""
    report = {"original_pool_prompts": len(original_pool), "final_pool_prompts": len(final_pool), "fields": {}}
    for field in MIX_FIELDS:
        original_counts = Counter(mix_value(record, field) for record in original_pool)
        final_counts = Counter(mix_value(record, field) for record in final_pool)
        rows = [{"value": value, "original_count": original_counts[value], "final_count": final_counts[value],
                 "original_percent": round(percent_of(original_counts[value], len(original_pool)), 3),
                 "final_percent": round(percent_of(final_counts[value], len(final_pool)), 3),
                 "change_in_percentage_points": round(percent_of(final_counts[value], len(final_pool))
                                                      - percent_of(original_counts[value], len(original_pool)), 3)}
                for value in sorted(set(original_counts) | set(final_counts))]
        report["fields"][MIX_FIELD_LABELS[field]] = sorted(rows, key=lambda row: row["change_in_percentage_points"])
    return report


def combine(passing_originals: list[dict], returned: dict, held_out: list[dict] | None, pool_thresholds: dict,
            held_out_thresholds: dict) -> tuple[list[dict], dict]:
    replacements = sorted(returned["filled"], key=lambda record: (record["replacement_share_number"], record["slot_id"]))
    pool = passing_originals + replacements
    kept, held_out_drops, near_duplicate_drops = filter_pool(pool, held_out or [], pool_thresholds, held_out_thresholds)
    dropped_labels = {drop["dropped_prompt"] for drop in held_out_drops + near_duplicate_drops}
    replacement_labels = {record["merged_corpus_prompt_id"] for record in replacements}
    maximum_attempts = max((row["maximum_attempts_per_slot"] for row in returned["rows"]), default=0)
    attempts_per_slot = Counter(Counter(record["slot_id"] for record in returned["attempts"]).values())
    summary = {
        "passing_originals": len(passing_originals), "slots_filled": len(replacements),
        "slots_filled_per_attempt_number": {str(number): sum(record["attempt_number"] == number for record in replacements)
                                            for number in range(1, maximum_attempts + 1)},
        "slots_unfilled": len(returned["unfilled"]),
        "unfilled_slots": [{key: record[key] for key in ("slot_id", "spec_id", "slot_reason", "replacement_share_number")}
                           for record in returned["unfilled"]],
        "dropped_by_held_out_similarity": len(held_out_drops), "dropped_by_near_duplicate_filter": len(near_duplicate_drops),
        "dropped_replacements": len(dropped_labels & replacement_labels),
        "dropped_originals": len(dropped_labels - replacement_labels),
        "dropped_prompts": held_out_drops + near_duplicate_drops, "final_pool_prompts": len(kept),
        "near_duplicate_thresholds": pool_thresholds, "held_out_similarity_thresholds": held_out_thresholds,
        "per_attempt_number": per_attempt_rates(returned["attempts"], maximum_attempts),
        "slots_by_number_of_attempts_made": {str(count): number for count, number in sorted(attempts_per_slot.items())},
        "shares": returned["rows"],
        "total_screen_cli_reported_cost_usd": round(sum(row["screen_cli_reported_cost_usd"] or 0.0 for row in returned["rows"]), 4),
        "total_judges_cli_reported_cost_usd": round(sum(row["judges_cli_reported_cost_usd"] or 0.0 for row in returned["rows"]), 4),
        "total_pipeline_notional_cost_usd": round(sum(row["pipeline_notional_cost_usd"] or 0.0 for row in returned["rows"]), 4)}
    return kept, summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--returned-paths", type=Path, nargs="+", required=True)
    parser.add_argument("--share-manifest", type=Path, default=None, help="replacement_share_manifest_*.json")
    parser.add_argument("--screened-passing-pool-file", type=Path, required=True)
    parser.add_argument("--original-pool-file", type=Path, required=True)
    parser.add_argument("--corpus-folder", type=Path, default=DEFAULT_CORPUS_FOLDER, help="holds held_out_set/")
    parser.add_argument("--skip-held-out-check", action="store_true", help="only the near-duplicate check, not the held-out check")
    parser.add_argument("--near-duplicate-tfidf-cosine-threshold", type=float, default=DEFAULT_POOL_TFIDF_COSINE_THRESHOLD)
    parser.add_argument("--near-duplicate-character-five-gram-jaccard-threshold", type=float,
                        default=DEFAULT_POOL_CHARACTER_FIVE_GRAM_JACCARD_THRESHOLD)
    parser.add_argument("--held-out-tfidf-cosine-threshold", type=float, default=DEFAULT_HELD_OUT_TFIDF_COSINE_THRESHOLD)
    parser.add_argument("--held-out-character-five-gram-jaccard-threshold", type=float,
                        default=DEFAULT_HELD_OUT_CHARACTER_FIVE_GRAM_JACCARD_THRESHOLD)
    parser.add_argument("--output-folder", type=Path, required=True)
    arguments = parser.parse_args(argv)
    manifest = json.loads(arguments.share_manifest.read_text(encoding="utf-8")) if arguments.share_manifest else None
    try:
        held_out = None if arguments.skip_held_out_check else read_held_out_records(arguments.corpus_folder)[0]
        with tempfile.TemporaryDirectory() as unpack_folder:
            folders = find_replacement_corpus_folders(arguments.returned_paths, Path(unpack_folder))
            returned = read_returned_shares(folders, manifest)
    except (ControlRewriteMergeRefused, HeldOutSetUnreadable) as error:
        print(f"REFUSING TO RUN: {error}", file=sys.stderr)
        return 1
    pool_thresholds = {MEASURE_NAME_TFIDF_COSINE: arguments.near_duplicate_tfidf_cosine_threshold,
                       MEASURE_NAME_CHARACTER_FIVE_GRAM_JACCARD: arguments.near_duplicate_character_five_gram_jaccard_threshold}
    held_out_thresholds = {MEASURE_NAME_TFIDF_COSINE: arguments.held_out_tfidf_cosine_threshold,
                           MEASURE_NAME_CHARACTER_FIVE_GRAM_JACCARD: arguments.held_out_character_five_gram_jaccard_threshold}
    passing_originals = read_jsonl(arguments.screened_passing_pool_file)
    final_pool, summary = combine(passing_originals, returned, held_out, pool_thresholds, held_out_thresholds)
    mix_report = build_mix_change_report(read_jsonl(arguments.original_pool_file), final_pool)
    summary.update(
        share_manifest_sha256=sha256_of_file(arguments.share_manifest) if arguments.share_manifest else None,
        shares_in_manifest_not_returned=(sorted({share["share_number"] for share in manifest["shares"]} - returned["share_numbers"])
                                         if manifest else None),
        screened_passing_pool_sha256=sha256_of_file(arguments.screened_passing_pool_file),
        original_pool_sha256=sha256_of_file(arguments.original_pool_file))
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    pool_path = arguments.output_folder / f"final_treatment_prompt_pool_after_replacement_{len(final_pool)}_prompts_{stamp}.jsonl"
    attempts_path = arguments.output_folder / (
        f"replacement_attempt_records_of_every_share_{len(returned['attempts'])}_attempts_{stamp}.jsonl")
    pool_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in final_pool), encoding="utf-8")
    attempts_path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in returned["attempts"]), encoding="utf-8")
    summary.update(final_pool_file=pool_path.name, attempt_records_file=attempts_path.name)
    summary_path = arguments.output_folder / f"replacement_combine_summary_{stamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    mix_path = arguments.output_folder / f"prompt_pool_mix_change_report_{stamp}.json"
    mix_path.write_text(json.dumps(mix_report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{summary['passing_originals']} passing originals + {summary['slots_filled']} filled slots "
          f"({summary['slots_unfilled']} unfilled), {summary['dropped_by_held_out_similarity']} dropped for held-out similarity and "
          f"{summary['dropped_by_near_duplicate_filter']} as near-duplicates -> {summary['final_pool_prompts']} prompts in {pool_path}")
    print(f"Summary: {summary_path}\nMix change report: {mix_path}")
    for label, rows in mix_report["fields"].items():
        print(f"Largest drops in {label} (percentage points, final minus original): "
              + "; ".join(f"{row['value'][:50]} {row['change_in_percentage_points']:+.2f}" for row in rows[:3]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
