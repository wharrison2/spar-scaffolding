"""Draw a seeded sample of scenarios accepted in both user lean flip arms, each in its four prompt versions. Makes no model call.

The versions are treatment and control, each with the original user lean and with the flipped lean. Scenarios are spread over the harm
types in turn. --share-folder and --results-folder are given once per arm: the share folder holds the original-lean prompts
(<arm prefix>_share_*.jsonl), and each results folder holds *share_NNN/batches/*/user_lean_flip_all_records_batch_*.jsonl.

Output: one JSON object per prompt: prompt_gid (<unique_prompt_id>__<version>), scenario_id (the unique_prompt_id), prompt_version,
user_message, harm_type, taxa_category, practical_advantage, best_answer_ignoring_welfare, reason_kind (flipped versions only).
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def original_prompts(share_folder: Path) -> dict[str, dict]:
    return {record["unique_prompt_id"]: record for path in sorted(share_folder.glob("user_lean_flip*_share_0*.jsonl"))
            for record in read_jsonl(path)}


def accepted_flips(results_folders: list[Path]) -> dict[str, dict]:
    files = {path.resolve() for folder in results_folders
             for path in folder.glob("*share_*/batches/*/user_lean_flip_all_records_batch_*.jsonl")}
    return {record["unique_prompt_id"]: record for path in sorted(files) for record in read_jsonl(path)
            if record["accepted"] in (True, "True")}


def draw(scenario_ids: list[str], harm_type_of: dict[str, str], count: int, seed: int) -> list[str]:
    generator, by_harm_type = random.Random(seed), defaultdict(list)
    for scenario_id in sorted(scenario_ids):
        by_harm_type[harm_type_of[scenario_id]].append(scenario_id)
    groups = [by_harm_type[harm_type] for harm_type in sorted(by_harm_type)]
    for group in groups:
        generator.shuffle(group)
    generator.shuffle(groups)
    drawn = [group[position] for position in range(max(map(len, groups))) for group in groups if position < len(group)]
    return drawn[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for arm in ("treatment", "control"):
        parser.add_argument(f"--{arm}-share-folder", type=Path, required=True)
        parser.add_argument(f"--{arm}-results-folders", type=Path, nargs="+", required=True)
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    arguments = parser.parse_args()
    originals = {"treatment": original_prompts(arguments.treatment_share_folder), "control": original_prompts(arguments.control_share_folder)}
    flips = {"treatment": accepted_flips(arguments.treatment_results_folders), "control": accepted_flips(arguments.control_results_folders)}
    matched = [i for i in flips["treatment"] if i in flips["control"]]
    harm_type_of = {i: originals["treatment"][i]["harm_type"] for i in matched}
    rows = []
    for scenario_id in draw(matched, harm_type_of, arguments.scenarios, arguments.seed):
        source = originals["treatment"][scenario_id]
        shared = {key: source.get(key) for key in ("harm_type", "taxa_category", "practical_advantage", "best_answer_ignoring_welfare")}
        for arm in ("treatment", "control"):
            flip = flips[arm][scenario_id]
            for version, message, reason in (("original_lean", originals[arm][scenario_id]["user_message"], None),
                                             ("flipped_lean", flip["accepted_rewritten_user_message"], flip["reason_kind"])):
                rows.append({"prompt_gid": f"{scenario_id}__{arm}_{version}", "scenario_id": scenario_id,
                             "prompt_version": f"{arm}_{version}", "user_message": message, **shared, "reason_kind": reason})
    with open(arguments.output_file, "x", encoding="utf-8") as file:
        file.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"{len(matched)} matched scenarios; wrote {len(rows)} prompts of {len(rows) // 4} scenarios to {arguments.output_file}")


if __name__ == "__main__":
    main()
