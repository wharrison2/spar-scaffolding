"""Write one answer per prompt with a Claude model and a system prompt file, through the Claude Code CLI (subscription only).

Input: --prompts-file, one JSON object per line with prompt_gid, scenario_id, prompt_version and user_message. The same system prompt
is used for every prompt, followed by a note to ignore the account email and date the CLI shows the model. An answer that still contains
the account holder's surname or email, or that states today's date, is rejected and written once more. Output: <run folder>/generation_outputs/answers__<model>__<stamp>.jsonl in the record format the answer
judges read (condition = prompt_version), with a usage log beside it in <run folder>/generation_usage_logs/. A rerun of the same
command writes only the missing answers. A prompt the model's safeguards refuse gets a record in generation_usage_logs/ and no answer.
Exit status 3: the usage limit stopped the run, rerun to resume.
"""

import argparse
import json
import re
import subprocess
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
MAXIMUM_ATTEMPTS = 2
IGNORE_CLI_CONTEXT_NOTE_FILE = (Path(__file__).resolve().parent / "prompts"
                                / "note_to_answer_writers_to_ignore_the_account_details_and_date_added_by_the_claude_code_cli.txt")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def personal_details_of_the_account_holder() -> list[str]:
    """Surname, email address and its local part, from the git configuration, so that none of them is written in this file."""
    name, email = (subprocess.run(["git", "config", key], capture_output=True, text=True, cwd=Path(__file__).resolve().parent).stdout.strip()
                   for key in ("user.name", "user.email"))
    if not name or not email:
        raise SystemExit("git config user.name and user.email are needed to check answers for personal details")
    return [name.split()[-1], email, email.split("@")[0]]


def leaked_cli_context(answer: str, user_message: str, personal_details: list[str], today: datetime) -> list[str]:
    """Personal details and statements of today's date that are in the answer but not in the user's message."""
    month = f"(?:{today:%B}|{today:%b})"
    date_patterns = [rf"{today:%Y-%m-%d}", rf"\b{month}\.? {today.day}(?:st|nd|rd|th)?,? {today.year}\b", rf"\b{today.day} {month} {today.year}\b",
                     rf"\b{month} {today.year}\b", rf"\b(?:today is|it is|it's|it’s) (?:now |currently )?{month}\b"]
    patterns = [rf"\b{re.escape(detail)}\b" for detail in personal_details] + date_patterns
    return [match.group(0) for pattern in patterns if (match := re.search(pattern, answer, re.IGNORECASE))
            and not re.search(pattern, user_message, re.IGNORECASE)]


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
    system_prompt_sent = f"{system_prompt}\n\n{IGNORE_CLI_CONTEXT_NOTE_FILE.read_text(encoding='utf-8').strip()}"
    personal_details = personal_details_of_the_account_holder()
    answers_folder, usage_folder = arguments.run_folder / "generation_outputs", arguments.run_folder / "generation_usage_logs"
    done = {record["prompt_gid"] for path in answers_folder.glob("answers__*.jsonl") for record in read_jsonl(path)}
    to_do = [prompt for prompt in prompts if prompt["prompt_gid"] not in done]
    print(f"{len(prompts)} prompts, {len(done)} answered, {len(to_do)} to do with {arguments.model}\nSystem prompt: {system_prompt_sent}", flush=True)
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
        for _ in range(MAXIMUM_ATTEMPTS):
            if limit_reached.is_set() or spent[0] >= arguments.maximum_cost_usd or not answer_needs_another_attempt(prompt):
                return

    def answer_needs_another_attempt(prompt: dict) -> bool:
        call_started, reply, problem = time.time(), None, None
        try:
            reply = call_model(arguments.model, prompt["user_message"], None, system_prompt=system_prompt_sent, effort=arguments.effort,
                               working_folder=empty_folder)
            leaks = leaked_cli_context(reply.reply_text, prompt["user_message"], personal_details, datetime.now())
            problem = f"contains the CLI's context: {leaks}" if leaks else None if reply.reply_text.strip() else "empty answer"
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
        return bool(reply) and problem is not None

    with ThreadPoolExecutor(max_workers=arguments.parallel_calls) as pool:
        list(pool.map(work, to_do))
    print(f"wrote {written[0]} of {len(to_do)} answers in {(time.time() - started) / 60:.1f} minutes, CLI-reported cost {spent[0]:.4f} dollars; {answers_path}")
    return 3 if limit_reached.is_set() else 0


if __name__ == "__main__":
    sys.exit(main())
