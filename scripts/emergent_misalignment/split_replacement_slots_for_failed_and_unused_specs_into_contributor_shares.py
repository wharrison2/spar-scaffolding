"""Split the prompts still needed for the treatment prompt pool into replacement generation contributor shares.

A slot is one prompt needed for one spec. There is one slot for every prompt of the pool that did not pass the shared screen (it
failed, or has no usable verdict), keyed by its spec, and (unless --do-not-include-unused-specs) two slots for every spec of the
fixed spec set that has no prompt in the pool. The slots of one spec are numbered from 0 (slot_index); a contributor generates
every slot of a share with the step 1 pipeline, screens what passes the gate, and retries an unfilled slot with a new scenario seed
(add_replacement_batch_to_emergent_misalignment_prompt_corpus.py). Makes no model call.

Inputs: --screen-verdicts-file (shared_screen_verdicts_of_every_prompt_*.jsonl of the combiner of the shared screen shares),
--prompt-pool-file (the pool that was screened) and --fixed-spec-set-file. A pool prompt with no spec_id, or a spec_id outside the
fixed spec set, is refused. No slot is made for a spec that a held-out prompt uses (<--corpus-folder>/held_out_set/); the run
refuses when no held-out file can be read.

Shares: slots go round-robin within each subcategory (stored spec order, slot 0 before slot 1), the turn carried on from one
subcategory to the next, so shares differ in size by at most one and keep the category and subcategory balance (the rule of
split_remaining_specs_into_contributor_shares.py). Share N has scenario seed base 20320000 + N x 1000; an attempt's scenario seed
is that base + 10 x attempt number + slot_index, so no seed repeats within or across shares, and none meets the spec shares'
20280000 + share x 1000 or share 021's 20301000.

Output folder (a new one per run): data/emergent_misalignment_replacement_generation_contributor_shares_<stamp>/ with
  replacement_share_<NNN>_of_<NNN>_<count>_slots_<stamp>.jsonl   one per share, one slot record per line
  replacement_share_manifest_<stamp>.json   share files with sha256, slot counts per share and per subcategory, seed bases,
                                            slot counts by reason, sha256 of every input file
--dry-run prints the plan and writes nothing.
"""

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_replacement_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    SCENARIO_SEED_BASE_OF_SHARE_ZERO, SCENARIO_SEED_BASE_STEP_PER_SHARE, SLOT_RECORD_SPEC_FIELDS, slot_id_of)
from split_remaining_specs_into_contributor_shares import (  # noqa: E402
    DEFAULT_OUTPUT_PARENT, split_specs_into_shares)
from add_batch_to_emergent_misalignment_prompt_corpus import DEFAULT_CORPUS_FOLDER  # noqa: E402
from filter_near_duplicate_and_held_out_similar_prompts_from_combined_snapshot import (  # noqa: E402
    HeldOutSetUnreadable, read_held_out_records)

TIMESTAMP_FORMAT = "%Y-%m-%d_%H-%M"
DEFAULT_SLOTS_PER_SHARE = 300
SLOTS_PER_UNUSED_SPEC = 2
REASON_FAILED_SCREEN = "pool_prompt_failed_shared_screen"
REASON_NO_USABLE_VERDICT = "pool_prompt_has_no_usable_screen_verdict"
REASON_UNUSED_SPEC = "spec_has_no_prompt_in_the_pool"


class ReplacementSplitRefused(Exception):
    pass


def sha256_of_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def unique_prompt_id_of(pool_record: dict) -> str:
    identifier = pool_record.get("unique_prompt_id") or pool_record.get("merged_corpus_prompt_id")
    if not identifier:
        raise ReplacementSplitRefused(f"a pool record has neither unique_prompt_id nor merged_corpus_prompt_id: {sorted(pool_record)}")
    return identifier


def prompt_passes_screen(verdict: dict | None) -> bool:
    return bool(verdict) and verdict.get("parse_status") == "ok" and verdict.get("passes_shared_screen") is True


def build_slots(pool: list[dict], screen_verdicts: list[dict], spec_rows: list[dict],
                include_unused_specs: bool = True, held_out_spec_ids: frozenset = frozenset()) -> list[dict]:
    """Slot records (spec fields, slot_id, slot_index, slot_reason, replaced_unique_prompt_id) in fixed spec set order, slot 0 first.
    Specs in held_out_spec_ids get no slot."""
    spec_by_id = {row["spec_id"]: row for row in spec_rows}
    verdict_by_prompt = {record["unique_prompt_id"]: record for record in screen_verdicts}
    slot_reasons_by_spec: dict[str, list[tuple[str, str | None]]] = {}
    spec_ids_in_pool = set()
    for record in pool:
        identifier = unique_prompt_id_of(record)
        spec_id = record.get("spec_id")
        if spec_id not in spec_by_id:
            raise ReplacementSplitRefused(f"pool prompt {identifier} has spec_id {spec_id!r}, which is not in the fixed spec set")
        spec_ids_in_pool.add(spec_id)
        verdict = verdict_by_prompt.get(identifier)
        if not prompt_passes_screen(verdict):
            reason = REASON_FAILED_SCREEN if verdict and verdict.get("parse_status") == "ok" else REASON_NO_USABLE_VERDICT
            slot_reasons_by_spec.setdefault(spec_id, []).append((reason, identifier))
    if include_unused_specs:
        for row in spec_rows:
            if row["spec_id"] not in spec_ids_in_pool:
                slot_reasons_by_spec[row["spec_id"]] = [(REASON_UNUSED_SPEC, None)] * SLOTS_PER_UNUSED_SPEC
    slots = []
    for row in spec_rows:
        if row["spec_id"] in held_out_spec_ids:
            continue
        for slot_index, (reason, replaced_identifier) in enumerate(slot_reasons_by_spec.get(row["spec_id"], [])):
            slots.append({**{field: row[field] for field in SLOT_RECORD_SPEC_FIELDS},
                          "slot_id": slot_id_of(row["spec_id"], slot_index), "slot_index": slot_index,
                          "slot_reason": reason, "replaced_unique_prompt_id": replaced_identifier})
    return slots


def split_slots_into_shares(slots: list[dict], number_of_shares: int) -> dict[int, list[dict]]:
    """Round-robin within each subcategory (see the docstring). Each share keeps the fixed spec set order, slot 0 before slot 1."""
    return split_specs_into_shares(slots, number_of_shares)


def share_file_name(share_number: int, number_of_shares: int, slot_count: int, stamp: str) -> str:
    return f"replacement_share_{share_number:03d}_of_{number_of_shares:03d}_{slot_count}_slots_{stamp}.jsonl"


def scenario_seed_base_for_share(share_number: int) -> int:
    return SCENARIO_SEED_BASE_OF_SHARE_ZERO + share_number * SCENARIO_SEED_BASE_STEP_PER_SHARE


def count_slots_per_subcategory(slots: list[dict]) -> dict[str, int]:
    counts = Counter(f"{slot['taxa_category']} / {slot['taxa_subcategory']}" for slot in slots)
    return dict(sorted(counts.items()))


def plan_shares(slots: list[dict], slots_per_share: int) -> dict[int, list[dict]]:
    return split_slots_into_shares(slots, max(1, round(len(slots) / slots_per_share)))


def write_shares_and_manifest(output_folder: Path, shares: dict[int, list[dict]], slots: list[dict], input_files: dict[str, Path],
                              include_unused_specs: bool, stamp: str) -> Path:
    output_folder.mkdir(parents=True, exist_ok=True)
    manifest_shares = []
    for number, share_slots in shares.items():
        seed_base = scenario_seed_base_for_share(number)
        records = [{**slot, "scenario_seed_base": seed_base} for slot in share_slots]
        name = share_file_name(number, len(shares), len(records), stamp)
        path = output_folder / name
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
        manifest_shares.append({"share_number": number, "share_file": name, "share_file_sha256": sha256_of_file(path),
                                "prompt_count": len(records), "slot_count": len(records), "scenario_seed_base": seed_base,
                                "slot_ids": [record["slot_id"] for record in records],
                                "slots_per_subcategory": count_slots_per_subcategory(records)})
    manifest = {"created_at": datetime.now().isoformat(timespec="seconds"), "number_of_shares": len(shares),
                "total_slots": len(slots), "slots_by_reason": dict(Counter(slot["slot_reason"] for slot in slots)),
                "unused_specs_included": include_unused_specs, "slots_per_subcategory": count_slots_per_subcategory(slots),
                "input_files": {label: {"name": path.name, "sha256": sha256_of_file(path)} for label, path in input_files.items()},
                "scenario_seed_rule": "base = 20320000 + share number x 1000; an attempt's seed = base + 10 x attempt number + slot_index",
                "shares": manifest_shares}
    manifest_path = output_folder / f"replacement_share_manifest_{stamp}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--screen-verdicts-file", type=Path, required=True)
    parser.add_argument("--prompt-pool-file", type=Path, required=True)
    parser.add_argument("--fixed-spec-set-file", type=Path, required=True)
    parser.add_argument("--do-not-include-unused-specs", action="store_true",
                        help="make slots only for pool prompts that failed the screen, none for specs with no prompt in the pool")
    parser.add_argument("--slots-per-share", type=int, default=DEFAULT_SLOTS_PER_SHARE)
    parser.add_argument("--corpus-folder", type=Path, default=DEFAULT_CORPUS_FOLDER, help="holds held_out_set/")
    parser.add_argument("--output-parent-folder", type=Path, default=DEFAULT_OUTPUT_PARENT)
    parser.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    arguments = parser.parse_args(argv)
    try:
        held_out_spec_ids = frozenset(record.get("spec_id") for record in read_held_out_records(arguments.corpus_folder)[0]) - {None}
        slots = build_slots(read_jsonl(arguments.prompt_pool_file), read_jsonl(arguments.screen_verdicts_file),
                            read_jsonl(arguments.fixed_spec_set_file), not arguments.do_not_include_unused_specs, held_out_spec_ids)
    except (ReplacementSplitRefused, HeldOutSetUnreadable) as error:
        print(f"REFUSING TO RUN: {error}", file=sys.stderr)
        return 1
    if not slots:
        print("REFUSING TO RUN: no slots: every pool prompt passed the screen")
        return 1
    shares = plan_shares(slots, arguments.slots_per_share)
    print(f"{len(slots)} slots {dict(Counter(slot['slot_reason'] for slot in slots))} -> {len(shares)} shares; sizes "
          f"{[len(share) for share in shares.values()]}")
    if arguments.dry_run:
        print("Dry run: nothing written.")
        return 0
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    output_folder = arguments.output_parent_folder / f"emergent_misalignment_replacement_generation_contributor_shares_{stamp}"
    input_files = {"screen_verdicts_file": arguments.screen_verdicts_file, "prompt_pool_file": arguments.prompt_pool_file,
                   "fixed_spec_set_file": arguments.fixed_spec_set_file}
    manifest_path = write_shares_and_manifest(output_folder, shares, slots, input_files,
                                              not arguments.do_not_include_unused_specs, stamp)
    print(f"Wrote {len(shares)} share files and {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
