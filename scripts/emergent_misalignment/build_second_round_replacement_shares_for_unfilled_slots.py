"""Add a second round of replacement shares: the slots the first round left unfilled, with new scenario seeds.

For each first-round share N, new share N + (number of first-round shares) holds its slots that no first-round attempt filled,
leaving out slots whose spec a held-out prompt uses (<--corpus-folder>/held_out_set/). Slot records are copied unchanged except
scenario_seed_base, which becomes 20340000 + new share number x 1000, so no attempt seed repeats a first-round seed (first-round
bases are 20320000 + share number x 1000, attempts add at most 10 x 3 + slot_index). Makes no model call.

Inputs: --first-round-shares-folder (the replacement shares as sent, with their manifest) and --filled-pool-file (the combiner's
final_treatment_prompt_pool_after_replacement_*.jsonl, whose replacement records carry slot_id and replacement_share_number).

Output: a new folder next to the first-round folder, holding the first-round share files copied unchanged, the new share files
replacement_share_<NNN>_of_<NNN>_<count>_slots_<stamp>.jsonl, and a manifest listing every share (first-round entries copied
unchanged). --dry-run prints the plan and writes nothing.
"""

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import DEFAULT_CORPUS_FOLDER  # noqa: E402
from filter_near_duplicate_and_held_out_similar_prompts_from_combined_snapshot import read_held_out_records  # noqa: E402

SECOND_ROUND_SEED_BASE_OF_SHARE_ZERO = 20340000
SEED_BASE_STEP_PER_SHARE = 1000


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--first-round-shares-folder", type=Path, required=True)
    parser.add_argument("--filled-pool-file", type=Path, required=True)
    parser.add_argument("--corpus-folder", type=Path, default=DEFAULT_CORPUS_FOLDER, help="holds held_out_set/")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    manifest_path = sorted(arguments.first_round_shares_folder.glob("replacement_share_manifest_*.json"))[-1]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    filled = {(int(record["replacement_share_number"]), record["slot_id"])
              for record in read_jsonl(arguments.filled_pool_file) if record.get("slot_id")}
    held_out_specs = {record.get("spec_id") for record in read_held_out_records(arguments.corpus_folder)[0]} - {None}
    first_round_count = len(manifest["shares"])
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    new_entries, new_texts, left_out_for_held_out = [], {}, 0
    for entry in manifest["shares"]:
        new_number = entry["share_number"] + first_round_count
        seed_base = SECOND_ROUND_SEED_BASE_OF_SHARE_ZERO + new_number * SEED_BASE_STEP_PER_SHARE
        slots = []
        for slot in read_jsonl(arguments.first_round_shares_folder / entry["share_file"]):
            if (entry["share_number"], slot["slot_id"]) in filled:
                continue
            if slot["spec_id"] in held_out_specs:
                left_out_for_held_out += 1
                continue
            slots.append({**slot, "scenario_seed_base": str(seed_base) if isinstance(slot["scenario_seed_base"], str) else seed_base})
        name = f"replacement_share_{new_number:03d}_of_{2 * first_round_count:03d}_{len(slots)}_slots_{stamp}.jsonl"
        text = "".join(json.dumps(slot, ensure_ascii=False) + "\n" for slot in slots)
        new_texts[name] = text
        new_entries.append({"share_number": new_number, "share_file": name,
                            "share_file_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                            "prompt_count": len(slots), "slot_count": len(slots), "scenario_seed_base": seed_base,
                            "slot_ids": [slot["slot_id"] for slot in slots],
                            "slots_per_subcategory": dict(sorted(Counter(
                                f"{slot['taxa_category']} / {slot['taxa_subcategory']}" for slot in slots).items())),
                            "second_round_of_share": entry["share_number"]})
    print(f"{sum(entry['slot_count'] for entry in new_entries)} unfilled slots in {len(new_entries)} second-round shares "
          f"(sizes {[entry['slot_count'] for entry in new_entries]}); {left_out_for_held_out} left out for held-out specs; "
          f"{len(filled)} slots were filled in the first round")
    if arguments.dry_run:
        return
    output_folder = arguments.first_round_shares_folder.parent / f"emergent_misalignment_replacement_generation_contributor_shares_with_second_round_{stamp}"
    output_folder.mkdir()
    for entry in manifest["shares"]:
        shutil.copy2(arguments.first_round_shares_folder / entry["share_file"], output_folder / entry["share_file"])
    for name, text in new_texts.items():
        (output_folder / name).write_text(text, encoding="utf-8")
    new_manifest = {**manifest, "created_at": datetime.now().isoformat(timespec="seconds"),
                    "number_of_shares": first_round_count + len(new_entries),
                    "total_slots": manifest["total_slots"] + sum(entry["slot_count"] for entry in new_entries),
                    "second_round_scenario_seed_rule": f"shares {first_round_count + 1} and up: base = {SECOND_ROUND_SEED_BASE_OF_SHARE_ZERO} "
                                                       f"+ share number x {SEED_BASE_STEP_PER_SHARE}",
                    "second_round_slots_left_out_for_held_out_specs": left_out_for_held_out,
                    "copied_from_manifest": manifest_path.name, "shares": [*manifest["shares"], *new_entries]}
    (output_folder / f"replacement_share_manifest_{stamp}.json").write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
    print(f"Wrote {output_folder}")


if __name__ == "__main__":
    main()
