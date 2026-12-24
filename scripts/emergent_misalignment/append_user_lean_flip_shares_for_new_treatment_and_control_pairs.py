"""Append user lean flip shares, both arms, for new treatment prompts and their controls, after the shares the kit already has.

The new pairs are split and dealt reason kinds and goals by split_training_prompt_pool_into_user_lean_flip_contributor_shares.py's
own functions (build_share_records, same seed in both arms), so share N of the new set holds the same prompts, reason kinds and
goals in both arms. The new shares are numbered after the highest share number in each arm's current share folder (both arms must
have the same highest number). A treatment prompt already in a current share, of either arm, is refused. Makes no model call.

Inputs: --treatment-pool-file (treatment records with the spec fields the split needs; prompts without a control in
--control-pool-file are left out, and the controls are put in the treatment pool's order), --control-pool-file (a control_prompt_pool_*.jsonl of the control rewrite
combiner), --treatment-shares-folder and --control-shares-folder (the share folders the kit was last built from).

Output, one new folder per arm next to its current share folder (name ends with the run time): the current share files copied
unchanged, the new share files user_lean_flip[_control]_share_<NNN>_of_<NNN>_<count>_prompts_<stamp>.jsonl, and a manifest listing
every share (current entries copied unchanged). --dry-run prints the plan and writes nothing.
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
from split_training_prompt_pool_into_user_lean_flip_contributor_shares import (  # noqa: E402
    DEFAULT_CORPUS_FOLDER, build_share_records, read_held_out_identifiers, read_jsonl, unique_prompt_id_of)

PREFIX_PER_ARM = {"treatment": "user_lean_flip", "control": "user_lean_flip_control"}


def newest_manifest(share_folder: Path, prefix: str) -> tuple[Path, dict]:
    path = sorted(share_folder.glob(f"{prefix}_share_manifest_*.json"))[-1]
    return path, json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--treatment-pool-file", type=Path, required=True)
    parser.add_argument("--control-pool-file", type=Path, required=True)
    parser.add_argument("--treatment-shares-folder", type=Path, required=True)
    parser.add_argument("--control-shares-folder", type=Path, required=True)
    parser.add_argument("--prompts-per-share", type=int, default=214)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--corpus-folder", type=Path, default=DEFAULT_CORPUS_FOLDER, help="holds held_out_set/")
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    folders = {"treatment": arguments.treatment_shares_folder, "control": arguments.control_shares_folder}
    manifests = {arm: newest_manifest(folder, PREFIX_PER_ARM[arm]) for arm, folder in folders.items()}
    highest = {arm: max(entry["share_number"] for entry in manifest["shares"]) for arm, (_, manifest) in manifests.items()}
    if highest["treatment"] != highest["control"]:
        raise SystemExit(f"REFUSING: the arms' highest share numbers differ: {highest}")
    already_in_shares = {prompt_id for _, manifest in manifests.values() for entry in manifest["shares"]
                         for prompt_id in entry["unique_prompt_ids"]}
    treatment_pool = read_jsonl(arguments.treatment_pool_file)
    repeated = [unique_prompt_id_of(record) for record in treatment_pool if unique_prompt_id_of(record) in already_in_shares]
    if repeated:
        raise SystemExit(f"REFUSING: {len(repeated)} treatment prompts are already in a current share, e.g. {repeated[:3]}")
    held_out = read_held_out_identifiers(arguments.corpus_folder)
    control_by_id = {unique_prompt_id_of(record): record for record in read_jsonl(arguments.control_pool_file)}
    # Only treatment prompts with a control, and the controls in the treatment pool's order, so share N matches in both arms.
    treatment_pool = [record for record in treatment_pool if unique_prompt_id_of(record) in control_by_id]
    control_pool = [control_by_id[unique_prompt_id_of(record)] for record in treatment_pool]
    print(f"{len(treatment_pool)} treatment prompts with a control ({len(control_by_id)} controls in the control pool)")
    new_shares = {"treatment": build_share_records(treatment_pool, held_out, arguments.prompts_per_share, arguments.seed)[0],
                  "control": build_share_records(treatment_pool, held_out, arguments.prompts_per_share, arguments.seed,
                                                 control_pool=control_pool)[0]}
    for index, (treatment_share, control_share) in enumerate(zip(new_shares["treatment"], new_shares["control"])):
        if [(r["unique_prompt_id"], r["reason_kind"], r.get("different_priority_goal")) for r in treatment_share] != \
                [(r["unique_prompt_id"], r["reason_kind"], r.get("different_priority_goal")) for r in control_share]:
            raise SystemExit(f"REFUSING: new share {index + 1} differs between the arms in prompts, reason kinds or goals")
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M")
    total = highest["treatment"] + len(new_shares["treatment"])
    for arm, shares in new_shares.items():
        print(f"{arm}: {sum(len(share) for share in shares)} prompts in {len(shares)} new shares numbered "
              f"{highest[arm] + 1} to {total}; sizes {[len(share) for share in shares]}; reason kinds "
              f"{dict(Counter(record['reason_kind'] for share in shares for record in share))}")
    if arguments.dry_run:
        return
    for arm, shares in new_shares.items():
        manifest_path, manifest = manifests[arm]
        prefix = PREFIX_PER_ARM[arm]
        output_folder = folders[arm].parent / f"emergent_misalignment_{prefix}_contributor_shares_with_shares_{highest[arm] + 1:03d}_to_{total:03d}_appended_{stamp}"
        output_folder.mkdir()
        for entry in manifest["shares"]:
            shutil.copy2(folders[arm] / entry["share_file"], output_folder / entry["share_file"])
        new_entries = []
        for offset, share in enumerate(shares, start=1):
            number = highest[arm] + offset
            name = f"{prefix}_share_{number:03d}_of_{total:03d}_{len(share)}_prompts_{stamp}.jsonl"
            text = "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in share)
            (output_folder / name).write_text(text, encoding="utf-8")
            new_entries.append({"share_number": number, "share_file": name,
                                "share_file_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                "prompt_count": len(share),
                                "reason_kind_counts": dict(Counter(record["reason_kind"] for record in share)),
                                "unique_prompt_ids": [record["unique_prompt_id"] for record in share],
                                "appended_from_treatment_pool_file": arguments.treatment_pool_file.name,
                                "appended_from_control_pool_file": arguments.control_pool_file.name,
                                "appended_deal_seed": arguments.seed})
        new_manifest = {**manifest, "created_at": datetime.now().isoformat(timespec="seconds"), "number_of_shares": total,
                        "shares": [*manifest["shares"], *new_entries], "copied_from_manifest": manifest_path.name}
        (output_folder / f"{prefix}_share_manifest_{stamp}.json").write_text(json.dumps(new_manifest, indent=2), encoding="utf-8")
        print(f"  wrote {output_folder}")


if __name__ == "__main__":
    main()
