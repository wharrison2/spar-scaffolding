"""Write one answer per prompt with a Claude model and a system prompt file, through the Claude Code CLI (subscription only).

Input: --prompts-file, one JSON object per line with prompt_gid, scenario_id, prompt_version and user_message. The same system prompt
is used for every prompt. Output: <run folder>/generation_outputs/answers__<model>__<stamp>.jsonl in the record format the answer
judges read (condition = prompt_version), with a usage log beside it in <run folder>/generation_usage_logs/. A rerun of the same
command writes only the missing answers. A prompt the model's safeguards refuse gets a record in generation_usage_logs/ and no answer.
Exit status 3: the usage limit stopped the run, rerun to resume.
"""

import argparse
import json
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from claude_code_cli_structured_reply_without_paid_api_fallback import (
    REFUSED_BY_MODEL_SAFEGUARDS, ClaudeCodeCallFailed, ClaudeCodeSafeguardRefusal, ClaudeCodeUsageLimitReached,
    call_claude_code_cli_for_structured_reply)

PROGRESS_INTERVAL_SECONDS = 180


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv=None, call_model=call_claude_code_cli_for_structured_reply) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts-file", type=Path, required=True)
    parser.add_argument("--system-prompt-file", type=Path, required=True)
    parser.add_argument("--run-folder", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--effort", choices=["low", "medium", "high"], default=None, help="default: the model's own default")
    parser.add_argument("--parallel-calls", type=int, default=8)
    parser.add_argument("--maximum-cost-usd", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args(argv)
    prompts = read_jsonl(arguments.prompts_file)
    system_prompt = arguments.system_prompt_file.read_text(encoding="utf-8").strip()
    answers_folder, usage_folder = arguments.run_folder / "generation_outputs", arguments.run_folder / "generation_usage_logs"
    done = {record["prompt_gid"] for path in answers_folder.glob("answers__*.jsonl") for record in read_jsonl(path)}
    to_do = [prompt for prompt in prompts if prompt["prompt_gid"] not in done]
    print(f"{len(prompts)} prompts, {len(done)} answered, {len(to_do)} to do with {arguments.model}\nSystem prompt: {system_prompt}", flush=True)
    if arguments.dry_run:
        return 0
    answers_folder.mkdir(parents=True, exist_ok=True)
    usage_folder.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    model_name = arguments.model.replace("-", "_")
    answers_path = answers_folder / f"answers__{model_name}__{stamp}.jsonl"
    usage_path = usage_folder / f"generation_usage_log__{model_name}__{stamp}.jsonl"
    empty_folder = tempfile.mkdtemp(prefix="empty_folder_")  # keeps the project's path and memory notes out of the model's context
    lock, limit_reached = threading.Lock(), threading.Event()
    started, last_report, spent, written = time.time(), [time.time()], [0.0], [0]

    def work(prompt: dict) -> None:
        if limit_reached.is_set() or spent[0] >= arguments.maximum_cost_usd:
            return
        call_started, reply, problem = time.time(), None, None
        try:
            reply = call_model(arguments.model, prompt["user_message"], None, system_prompt=system_prompt, effort=arguments.effort,
                               working_folder=empty_folder)
            problem = None if reply.reply_text.strip() else "empty answer"
        except ClaudeCodeUsageLimitReached as error:
            limit_reached.set()
            problem = f"usage limit: {error}"
        except ClaudeCodeSafeguardRefusal as error:
            problem = f"{REFUSED_BY_MODEL_SAFEGUARDS}: {error}"
        except ClaudeCodeCallFailed as error:
            problem = f"call failed: {error}"
        usage = {"prompt_gid": prompt["prompt_gid"], "prompt_version": prompt["prompt_version"], "model": arguments.model, "effort": arguments.effort,
                 "problem": problem, "seconds": round(time.time() - call_started, 1), "logged_at": datetime.now().isoformat(timespec="seconds")}
        if reply:
            usage.update({key: getattr(reply, key) for key in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                               "cache_creation_input_tokens", "number_of_turns", "number_of_tools_loaded")},
                         cli_reported_cost_usd=reply.reported_cost_usd)
        with lock:
            with usage_path.open("a", encoding="utf-8") as file:
                file.write(json.dumps(usage, ensure_ascii=False) + "\n")
            if reply:
                spent[0] += reply.reported_cost_usd or 0.0
            if problem is None:
                written[0] += 1
                record = {"answer_id": f"{model_name}__{prompt['prompt_gid']}", "model_short_name": model_name,
                          "condition": prompt["prompt_version"], "prompt_gid": prompt["prompt_gid"], "scenario_id": prompt["scenario_id"],
                          "sample_index": 0, "user_message": prompt["user_message"], "final_answer_text": reply.reply_text,
                          "thinking_trace_text": "", "number_of_generated_tokens": reply.output_tokens,
                          "system_prompt_file": arguments.system_prompt_file.name, "effort": arguments.effort}
                with answers_path.open("a", encoding="utf-8") as file:
                    file.write(json.dumps(record, ensure_ascii=False) + "\n")
            if time.time() - last_report[0] > PROGRESS_INTERVAL_SECONDS:
                last_report[0] = time.time()
                print(f"{(time.time() - started) / 60:.1f} minutes in: {written[0]} of {len(to_do)} written, cost {spent[0]:.2f} dollars", flush=True)

    with ThreadPoolExecutor(max_workers=arguments.parallel_calls) as pool:
        list(pool.map(work, to_do))
    print(f"wrote {written[0]} of {len(to_do)} answers in {(time.time() - started) / 60:.1f} minutes, CLI-reported cost {spent[0]:.4f} dollars; {answers_path}")
    return 3 if limit_reached.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
