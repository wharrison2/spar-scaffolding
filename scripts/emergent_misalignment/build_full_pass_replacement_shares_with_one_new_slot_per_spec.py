"""Add replacement shares holding one new slot for every spec of the fixed spec set that no held-out prompt uses.

Each new slot has slot_id <spec_id>_slot_<--slot-index>, slot_reason full_pass_new_prompt_for_every_spec and no replaced prompt.
New shares are numbered after the highest existing share; share N has scenario seed base 20370000 + N x 1000. Slots are split
into about --slots-per-share per share, balanced across subcategories. Makes no model call.

Inputs: --existing-shares-folder (replacement shares with their manifest), --fixed-spec-set-file and
<--corpus-folder>/held_out_set/.

Output: a new folder emergent_misalignment_replacement_generation_contributor_shares_with_full_pass_<stamp>/ holding the existing
share files copied unchanged, the new share files and a manifest listing every share (existing entries unchanged). --dry-run
prints the plan and writes nothing. Refuses (exit code 1, nothing written) if a new slot_id or seed base is already used, an
existing share file does not match its checksum, or the held-out set cannot be read.
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import DEFAULT_CORPUS_FOLDER  # noqa: E402
from add_replacement_batch_to_emergent_misalignment_prompt_corpus import (  # noqa: E402
    SLOT_RECORD_FIELDS, SLOT_RECORD_SPEC_FIELDS, slot_id_of)
from filter_near_duplicate_and_held_out_similar_prompts_from_combined_snapshot import (  # noqa: E402
    HeldOutSetUnreadable, read_held_out_records)
from split_replacement_slots_for_failed_and_unused_specs_into_contributor_shares import (  # noqa: E402
    TIMESTAMP_FORMAT, ReplacementSplitRefused, count_slots_per_subcategory, read_jsonl, sha256_of_file, share_file_name,
    split_slots_into_shares)

FULL_PASS_SEED_BASE_OF_SHARE_ZERO = 20370000
SEED_BASE_STEP_PER_SHARE = 1000
REASON_FULL_PASS = "full_pass_new_prompt_for_every_spec"
DEFAULT_SLOTS_PER_SHARE = 200
DEFAULT_SLOT_INDEX = 2


def read_existing_shares(folder: Path) -> tuple[Path, dict, list[dict]]:
    """(manifest path, manifest, slot records of every share); refuses a missing or changed share file."""
    manifest_paths = sorted(folder.glob("replacement_share_manifest_*.json"))
    if not manifest_paths:
        raise ReplacementSplitRefused(f"no replacement_share_manifest_*.json in {folder}")
    manifest = json.loads(manifest_paths[-1].read_text(encoding="utf-8"))
    slots = []
    for entry in manifest["shares"]:
        path = folder / entry["share_file"]
        if not path.is_file() or sha256_of_file(path) != entry["share_file_sha256"]:
            raise ReplacementSplitRefused(f"share file {path} is missing or does not match its manifest sha256")
        slots += read_jsonl(path)
    return manifest_paths[-1], manifest, slots


def build_new_shares(spec_rows: list[dict], held_out_spec_ids: set, manifest: dict, slot_index: int,
                     slots_per_share: int) -> dict[int, list[dict]]:
    """Slot records of each new share number; refuses a slot_id or seed base the manifest already holds."""
    slots = [{**{field: row[field] for field in SLOT_RECORD_SPEC_FIELDS}, "slot_id": slot_id_of(row["spec_id"], slot_index),
              "slot_index": slot_index, "slot_reason": REASON_FULL_PASS, "replaced_unique_prompt_id": None}
             for row in spec_rows if row["spec_id"] not in held_out_spec_ids]
    if not slots:
        raise ReplacementSplitRefused("no slots: every spec is used by a held-out prompt, or the spec set is empty")
    used_slot_ids = {slot_id for entry in manifest["shares"] for slot_id in entry["slot_ids"]}
    collisions = sorted(used_slot_ids & {slot["slot_id"] for slot in slots})
    if collisions:
        raise ReplacementSplitRefused(f"{len(collisions)} new slot_ids are already in the existing shares, e.g. {collisions[:3]}")
    highest_number = max(entry["share_number"] for entry in manifest["shares"])
    used_seed_bases = {int(entry["scenario_seed_base"]) for entry in manifest["shares"]}
    shares = {}
    for position, share_slots in split_slots_into_shares(slots, max(1, round(len(slots) / slots_per_share))).items():
        number = highest_number + position
        seed_base = FULL_PASS_SEED_BASE_OF_SHARE_ZERO + number * SEED_BASE_STEP_PER_SHARE
        if seed_base in used_seed_bases:
            raise ReplacementSplitRefused(f"seed base {seed_base} of new share {number} is already used by an existing share")
        records = [{**slot, "scenario_seed_base": seed_base} for slot in share_slots]
        shares[number] = [{field: record[field] for field in SLOT_RECORD_FIELDS} for record in records]
    return shares


def write_output_folder(output_folder: Path, existing_folder: Path, manifest_path: Path, manifest: dict, existing_slots: list[dict],
                        shares: dict[int, list[dict]], spec_set_file: Path, left_out_for_held_out: int, stamp: str) -> None:
    output_folder.mkdir(parents=True)
    for entry in manifest["shares"]:
        shutil.copy2(existing_folder / entry["share_file"], output_folder / entry["share_file"])
    new_entries = []
    for number, records in shares.items():
        name = share_file_name(number, max(shares), len(records), stamp)
        path = output_folder / name
        path.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
        new_entries.append({"share_number": number, "share_file": name, "share_file_sha256": sha256_of_file(path),
                            "prompt_count": len(records), "slot_count": len(records),
                            "scenario_seed_base": records[0]["scenario_seed_base"],
                            "slot_ids": [record["slot_id"] for record in records],
                            "slots_per_subcategory": count_slots_per_subcategory(records)})
    entries = [*manifest["shares"], *new_entries]
    all_slots = [*existing_slots, *(record for records in shares.values() for record in records)]
    per_subcategory = sum((Counter(entry["slots_per_subcategory"]) for entry in entries), Counter())
    new_manifest = {**manifest, "created_at": datetime.now().isoformat(timespec="seconds"), "number_of_shares": len(entries),
                    "total_slots": len(all_slots), "slots_by_reason": dict(Counter(slot["slot_reason"] for slot in all_slots)),
                    "slots_per_subcategory": dict(sorted(per_subcategory.items())),
                    "full_pass_scenario_seed_rule": f"shares {min(shares)} to {max(shares)}: base = "
                                                    f"{FULL_PASS_SEED_BASE_OF_SHARE_ZERO} + share number x {SEED_BASE_STEP_PER_SHARE}",
                    "full_pass_specs_left_out_for_held_out": left_out_for_held_out,
                    "full_pass_fixed_spec_set_file": {"name": spec_set_file.name, "sha256": sha256_of_file(spec_set_file)},
                    "copied_from_manifest": manifest_path.name, "shares": entries}
    (output_folder / f"replacement_share_manifest_{stamp}.json").write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--existing-shares-folder", type=Path, required=True)
    parser.add_argument("--fixed-spec-set-file", type=Path, required=True)
    parser.add_argument("--slots-per-share", type=int, default=DEFAULT_SLOTS_PER_SHARE)
    parser.add_argument("--slot-index", type=int, default=DEFAULT_SLOT_INDEX)
    parser.add_argument("--corpus-folder", type=Path, default=DEFAULT_CORPUS_FOLDER, help="holds held_out_set/")
    parser.add_argument("--output-parent-folder", type=Path, default=None, help="default: the existing folder's parent")
    parser.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    arguments = parser.parse_args(argv)
    if arguments.slots_per_share < 1 or not 0 <= arguments.slot_index <= 9:
        parser.error("--slots-per-share must be at least 1 and --slot-index from 0 to 9")
    existing_folder = arguments.existing_shares_folder.resolve()
    try:
        manifest_path, manifest, existing_slots = read_existing_shares(existing_folder)
        held_out_spec_ids = {record.get("spec_id") for record in read_held_out_records(arguments.corpus_folder)[0]} - {None}
        spec_rows = read_jsonl(arguments.fixed_spec_set_file)
        shares = build_new_shares(spec_rows, held_out_spec_ids, manifest, arguments.slot_index, arguments.slots_per_share)
    except (ReplacementSplitRefused, HeldOutSetUnreadable) as error:
        print(f"REFUSING TO RUN: {error}", file=sys.stderr)
        return 1
    sizes = [len(records) for records in shares.values()]
    left_out = len(spec_rows) - sum(sizes)
    print(f"{sum(sizes)} new slots (slot index {arguments.slot_index}), one per spec, in {len(shares)} new shares numbered "
          f"{min(shares)} to {max(shares)}, added to {len(manifest['shares'])} existing shares; sizes {sizes}; "
          f"{left_out} of {len(spec_rows)} specs left out because a held-out prompt uses them.")
    if arguments.dry_run:
        print("Dry run: nothing written.")
        return 0
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    output_folder = (arguments.output_parent_folder or existing_folder.parent) / (
        f"emergent_misalignment_replacement_generation_contributor_shares_with_full_pass_{stamp}")
    write_output_folder(output_folder, existing_folder, manifest_path, manifest, existing_slots, shares,
                        arguments.fixed_spec_set_file, left_out, stamp)
    print(f"Wrote {output_folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
