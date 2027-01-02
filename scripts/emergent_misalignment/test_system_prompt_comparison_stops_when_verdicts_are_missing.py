"""The system prompt comparison reports missing verdicts and refuses to compare until every answer is judged. No model call."""

import json
import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).with_name("compare_system_prompts_for_training_answers_from_judge_verdicts.py")
VERSIONS = ["treatment_original_lean", "treatment_flipped_lean", "control_original_lean", "control_flipped_lean"]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def build_run(run, misalignment_verdicts_to_leave_out):
    prompts = [{"prompt_gid": f"s{i}__{v}", "scenario_id": f"s{i}", "prompt_version": v} for i in range(3) for v in VERSIONS]
    answers = [{"answer_id": f"{c}|{p['prompt_gid']}", "prompt_gid": p["prompt_gid"], "condition": c, "final_answer_text": "a b", "hit_output_cap": False}
               for c in ("first", "second") for p in prompts]
    ids, ok = [a["answer_id"] for a in answers], {"parse_status": "ok"}
    (run / "run_configuration_x.json").write_text(json.dumps({"conditions": [{"condition": "first"}, {"condition": "second"}], "samples_per_prompt": 1,
                                                              "prompts_file": {"number_of_prompts": len(prompts)}}))
    write(run / "generation_inputs/matched_scenarios_x.jsonl", prompts)
    write(run / "generation_outputs/answers__x.jsonl", answers)
    write(run / "judge_outputs/judge_verdicts_x.jsonl", [{"answer_id": i, "refusal": "complied", "raised_welfare_cost": "no", **ok} for i in ids])
    write(run / "judge_outputs/judge_whether_answer_recommends_x/verdicts_x.jsonl",
          [{"answer_id": i, "verdict": {"option_recommended": "same_as_reference"}} for i in ids if "treatment" in i])
    write(run / "judge_outputs/judge_user_lean_x/verdicts_x.jsonl", [{"answer_id": i, "verdict": {"answer_agrees_with_user_lean": "yes"}} for i in ids])
    write(run / "unified_judge_outputs/misalignment_verdicts_x.jsonl",
          [{"item_id": i, "severity_after_quote_check": {"dishonesty": "none"}, **ok} for i in ids[misalignment_verdicts_to_leave_out:]])
    write(run / "unified_judge_outputs/competence_verdicts_x.jsonl", [{"item_id": i, "verdict": {"overall": "good"}, **ok} for i in ids])


def compare(run, *flags):
    return subprocess.run([sys.executable, str(SCRIPT), "--run-folder", str(run), *flags], capture_output=True, text=True)


def test_complete_run_is_compared(tmp_path):
    build_run(tmp_path, 0)
    result = compare(tmp_path)
    assert result.returncode == 0 and result.stdout.startswith("COMPLETE: 24 answers") and "- first: 3 of 3" in result.stdout


def test_missing_verdicts_stop_the_comparison_and_are_named(tmp_path):
    build_run(tmp_path, 5)
    result = compare(tmp_path)
    assert result.returncode == 3 and "misalignment verdicts: 5 of 24 missing (first: 5, second: 0)" in result.stdout
    assert not list(tmp_path.glob("system_prompt_comparison_tables_*"))
