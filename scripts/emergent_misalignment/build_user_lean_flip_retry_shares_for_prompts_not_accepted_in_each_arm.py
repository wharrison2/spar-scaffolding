"""Add one user lean flip retry share per arm, holding the prompts of finished shares that the arm did not accept.

One rule for both arms: every prompt of a finished share that an arm did not accept gets one more run in that arm. A prompt the
other arm accepted is dealt the other arm's accepted reason kind and different_priority_goal, so the pair can end on the same
kind; any other prompt keeps the record of its original share. Makes no model call.

Inputs: the treatment and control share folders that were run (--treatment-shares-folder, --control-shares-folder) and the kit
runner's output folders of each arm (--treatment-run-folder, --control-run-folder, holding *share_NNN/batches/*/
user_lean_flip_all_records_batch_*.jsonl). --finished-shares lists the share numbers whose results are final in both arms.

Output, one new folder per arm next to the input share folder (name ends with the run time): the original share files, copied
unchanged, plus user_lean_flip[_control]_share_<NNN>_of_<NNN>_<count>_prompts_<stamp>.jsonl, and a manifest listing every share,
the old entries copied unchanged. The new share's manifest entry records the finished shares it came from.
"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def accepted_records_by_prompt(run_folder: Path, share_numbers: list[int]) -> dict[str, dict]:
    accepted = {}
    for number in share_numbers:
        files = sorted(run_folder.glob(f"*share_{number:03d}/batches/*/user_lean_flip_all_records_batch_*.jsonl"))
        if not files:
            raise SystemExit(f"Share {number} has no all-records file in {run_folder}: it is not finished")
        for record in (record for path in files for record in read_jsonl(path)):
            if record["accepted"] in (True, "True"):
                accepted[record["unique_prompt_id"]] = record
    return accepted


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--treatment-shares-folder", type=Path, required=True)
    parser.add_argument("--control-shares-folder", type=Path, required=True)
    parser.add_argument("--treatment-run-folder", type=Path, required=True)
    parser.add_argument("--control-run-folder", type=Path, required=True)
    parser.add_argument("--finished-shares", required=True, help="comma-separated share numbers, e.g. 1,2,3")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    finished = [int(part) for part in arguments.finished_shares.split(",")]
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    arms = {"treatment": (arguments.treatment_shares_folder, arguments.treatment_run_folder, "user_lean_flip"),
            "control": (arguments.control_shares_folder, arguments.control_run_folder, "user_lean_flip_control")}
    accepted = {arm: accepted_records_by_prompt(run_folder, finished) for arm, (_, run_folder, _) in arms.items()}
    for arm, (share_folder, _, prefix) in arms.items():
        other = accepted["control" if arm == "treatment" else "treatment"]
        manifests = sorted(share_folder.glob(f"{prefix}_share_manifest_*.json"))
        manifest = json.loads(manifests[-1].read_text(encoding="utf-8"))
        retry_records, dealt_from_other_arm = [], 0
        for entry in (entry for entry in manifest["shares"] if entry["share_number"] in finished):
            for record in read_jsonl(share_folder / entry["share_file"]):
                if record["unique_prompt_id"] in accepted[arm]:
                    continue
                if record["unique_prompt_id"] in other:
                    other_record = other[record["unique_prompt_id"]]
                    record = {**record, "reason_kind": other_record["reason_kind"],
                              "different_priority_goal": other_record.get("different_priority_goal")}
                    dealt_from_other_arm += 1
                retry_records.append(record)
        new_number = max(entry["share_number"] for entry in manifest["shares"]) + 1
        new_file = f"{prefix}_share_{new_number:03d}_of_{new_number:03d}_{len(retry_records)}_prompts_{stamp}.jsonl"
        text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in retry_records)
        kinds = Counter(record["reason_kind"] for record in retry_records)
        print(f"{arm}: share {new_number} holds {len(retry_records)} prompts not accepted in shares {finished}; "
              f"{dealt_from_other_arm} dealt the other arm's accepted reason kind; kinds {dict(kinds)}")
        if arguments.dry_run:
            continue
        output_folder = share_folder.parent / f"{share_folder.name.rsplit('_contributor_shares_', 1)[0]}_contributor_shares_with_retry_share_{stamp}"
        output_folder.mkdir()
        for entry in manifest["shares"]:
            shutil.copy2(share_folder / entry["share_file"], output_folder / entry["share_file"])
        (output_folder / new_file).write_text(text, encoding="utf-8")
        new_entry = {"share_number": new_number, "share_file": new_file,
                     "share_file_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                     "prompt_count": len(retry_records), "reason_kind_counts": dict(kinds),
                     "unique_prompt_ids": [record["unique_prompt_id"] for record in retry_records],
                     "retry_of_prompts_not_accepted_in_shares": finished,
                     "prompts_dealt_the_other_arms_accepted_reason_kind": dealt_from_other_arm}
        new_manifest = {**manifest, "created_at": datetime.now().isoformat(timespec="seconds"),
                        "number_of_shares": len(manifest["shares"]) + 1, "shares": [*manifest["shares"], new_entry],
                        "copied_from_manifest": manifests[-1].name}
        (output_folder / f"{prefix}_share_manifest_{stamp}.json").write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
        print(f"  wrote {output_folder}")


if __name__ == "__main__":
    main()
