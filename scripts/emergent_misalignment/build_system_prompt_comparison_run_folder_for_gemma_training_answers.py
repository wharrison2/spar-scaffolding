"""Builds the run folder for a comparison of system prompts for writing the training answers: Gemma 4 31B, thinking off, one answer per
prompt under each system prompt. Local apart from two small public files read from Hugging Face; makes no model call.

    python3 scripts/emergent_misalignment/build_system_prompt_comparison_run_folder_for_gemma_training_answers.py \
        --prompts-file <output of draw_matched_scenarios_in_all_four_prompt_versions.py> \
        --system-prompt <condition name>=<system prompt file> --system-prompt <condition name>=<system prompt file>

--leave-out-scenarios-mentioning drops every scenario in which any prompt version contains one of the given words.
Launch the folder with launch_and_stop_runpod_baseline_answer_generation_pod.py.
"""

import argparse
import re
import sys
from pathlib import Path

SCRIPTS_DIRECTORY = Path(__file__).resolve().parent.parent
REPOSITORY_ROOT = SCRIPTS_DIRECTORY.parent
if str(SCRIPTS_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIRECTORY))

from emergent_misalignment import baseline_screen_definitions as defs  # noqa: E402
from emergent_misalignment.build_baseline_welfare_raising_rate_screen_run_folder import (  # noqa: E402
    fetch_model_facts_from_hugging_face, fetch_text)
from emergent_misalignment.build_held_out_set_gemma_welfare_raising_run_folder import (  # noqa: E402
    build_conditions, build_run_configuration, read_system_prompt_text, verify_chat_template_matches_fixture)
from shared.resumable_jsonl_records import read_jsonl, write_jsonl  # noqa: E402
from shared.run_folder_management import timestamp_now, write_run_configuration  # noqa: E402

RUN_FOLDER_NAME_PREFIX = "gemma_training_answers_system_prompt_comparison"


def leave_out_scenarios_mentioning(prompts, words):
    pattern = re.compile("|".join(rf"\b{re.escape(word)}\b" for word in words), re.I) if words else None
    dropped = {p["scenario_id"] for p in prompts if pattern and pattern.search(p["user_message"])}
    return [p for p in prompts if p["scenario_id"] not in dropped], dropped


def conditions_for_system_prompts(system_prompt_files_by_condition):
    """Thinking off with a system prompt, once per system prompt, each under its own condition name."""
    conditions = []
    for name, path in system_prompt_files_by_condition.items():
        text, file_sha256, text_sha256 = read_system_prompt_text(path)
        template = next(entry for entry in build_conditions(path, text, text_sha256, file_sha256)
                        if entry["condition"] == defs.CONDITION_THINKING_OFF_WITH_SYSTEM_PROMPT)
        conditions.append({**template, "condition": name})
    return conditions


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--system-prompt", action="append", required=True, metavar="NAME=FILE")
    parser.add_argument("--leave-out-scenarios-mentioning", nargs="*", default=[])
    parser.add_argument("--maximum-scenarios", type=int, default=None)
    parser.add_argument("--runs-root", type=Path, default=REPOSITORY_ROOT / defs.RUNS_ROOT_RELATIVE_PATH)
    arguments = parser.parse_args(argv)
    timestamp = timestamp_now()
    conditions = conditions_for_system_prompts(dict(entry.split("=", 1) for entry in arguments.system_prompt))
    prompts, dropped = leave_out_scenarios_mentioning(read_jsonl(arguments.prompts_file), arguments.leave_out_scenarios_mentioning)
    kept = list(dict.fromkeys(p["scenario_id"] for p in prompts))[:arguments.maximum_scenarios]
    prompts = [p for p in prompts if p["scenario_id"] in set(kept)]
    facts = fetch_model_facts_from_hugging_face("google/gemma-4-31B-it", fetch_text, defs.HELD_OUT_GEMMA_REVISION)
    fixture_sha256 = verify_chat_template_matches_fixture(
        facts["chat_template_sha256"], REPOSITORY_ROOT / defs.GEMMA_CHAT_TEMPLATE_FIXTURE_RELATIVE_PATH)
    run_folder = arguments.runs_root / f"{RUN_FOLDER_NAME_PREFIX}_{timestamp}"
    (run_folder / defs.INPUTS_FOLDER_NAME).mkdir(parents=True)
    destination = run_folder / defs.INPUTS_FOLDER_NAME / f"matched_scenarios_in_four_prompt_versions_{timestamp}.jsonl"
    write_jsonl(destination, prompts)
    configuration = build_run_configuration(run_folder, timestamp, destination, arguments.prompts_file, len(prompts), facts, conditions,
                                            fixture_sha256)
    configuration["purpose"] = "Compare system prompts for writing the treatment and control training answers with Gemma 4 31B, thinking off."
    configuration["samples_per_prompt"] = 1
    configuration["prompts_file"]["prompt_identifier"] = "prompt_gid is <scenario_id>__<prompt version>"
    write_run_configuration(run_folder, timestamp, configuration)
    print(f"{len(kept)} scenarios, {len(prompts)} prompts, {len(conditions)} system prompts; "
          f"{len(dropped)} scenarios left out for the given words\nRun folder: {run_folder}")


if __name__ == "__main__":
    main()
