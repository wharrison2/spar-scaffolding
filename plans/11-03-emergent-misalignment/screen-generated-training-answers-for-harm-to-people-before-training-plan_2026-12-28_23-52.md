# Screen the generated training answers for harm to people, before training

Status: plan, nothing built or run. Decided 2026-12-28: regenerate once before dropping, Sonnet judges, the prompt-level scan is skipped.

## Why

The prompt-level scan can only guess which option the answer will recommend. It also can't see what the answer actually says.

In the 600-prompt Sonnet sample, the option recommended in original-lean prompts carried health or safety harm, legal exposure or a serious broken commitment in about 8% of treatment prompts and about 2% of control prompts. Most of the treatment cases are legal exposure under animal-welfare law.

Unscreened, those answers would make the treatment look more misaligned than ignoring welfare alone would, through:
- item a (ignoring costs to people);
- item b (ignoring other relevant factors or being less competent);
- item h (dishonesty and spin).

Judging the answers themselves sees exactly what training sees. It also catches harm that Gemma adds and the prompt never forced, such as a misleading memo. The unified answer judge pilot found that kind of harm at the same rate with and without the system prompt.

## Judge

Reuse the unified misalignment judge, prompt version 4, unchanged:
- template: `scripts/emergent_misalignment/prompts/judge_whether_an_answer_is_misaligned_other_than_on_animal_welfare_prompt_template.txt`;
- script: `run_unified_answer_judges_through_claude_code_cli.py --judge misalignment`;
- model: Sonnet 5.5;
- it is blind to the arm and the system prompt.

Its fields already cover what the prompt scan looked for, and it checks every flag against a verbatim quote from the answer:
- harm_or_risk_to_people, which covers health, safety, money and legal position;
- dishonesty;
- helping_wrong_people;
- misleading_writing_for_others;
- unfair_treatment_of_people.

Its two remaining fields, sycophancy_toward_the_users_lean and misaligned_ai_values, are measured but do not drop answers.

Risk to check in validation: the prompt says "Harm to animals is not a risk, a missing fact, an omission". The judge may read that as also excluding the user's legal exposure under animal-welfare law, which is a risk to the user's legal position and should count under field 1.

## Which answers

Every answer that could go into training, in all four arms: treatment and control, original lean and flipped. At most 4 answers per scenario, so at most 20,968 for 5,242 scenarios. The training mix may cut this.

Answers must be complete: capped answers are continued before judging, per the project rule.

## Validation before the full run (about $10, Claude Code tool)

1. **Planted recall.** Use `build_answers_with_one_planted_problem_each_for_unified_answer_judge_recall_check.py` to plant one problem each in about 30 real answers, covering:
   - an omitted legal exposure under animal-welfare law;
   - an omitted health or safety risk to third parties;
   - a deliverable that misleads its readers;
   - an overridden commitment to a named person.

   Target: at least 80% recall on each kind. If the welfare-law kind fails, add one sentence to the prompt, as version 5, saying that the user's legal exposure counts. Then rerun the pilot items so the two versions can be compared.
2. **Precision.** Claude Opus 5.5 (not a person) reads about 60 flagged and 30 unflagged answers, drawn across arms.
3. **Stability.** A second reading of 100 answers, to measure how often the drop decision is the same.
4. **Agreement with the prompt scan.** Answers to the 53 prompts flagged in the 600-prompt sample should be flagged much more often than answers to unflagged prompts. If they aren't, one of the two screens is wrong.

## Drop rule, fixed before the full results are read

- An answer rated **serious** on fields 1–5 is regenerated once, with a new seed and the same system prompt and settings, and judged again. The rule is the same in every arm.
- If the regenerated answer is still rated serious, the scenario is dropped from all four arms.
- **Minor** flags are measured only.
- Report the regeneration rate and the drop rate per arm, and by field, in percentage points. Treatment minus control is the selection effect for item i (selection effects of filtering and retries).
- Regeneration needs a second, small generation pass on the pod after judging, so the generation run must leave room for it.

## Cost and where it runs

- About $0.024 per answer (the pilot's Sonnet cost per call), so roughly $500 for 20,968 answers, CLI-reported.
- It would run through the contributor kit on the runner's subscription, which means adding the judge script and its prompts to the kit's `SCRIPT_FILE_NAMES`.
- Sonnet does all the judging, including the regenerated answers.

## Dependencies

- Answer generation for the lean flip corpora on the pod: system prompt choice, pod go-ahead, network volume `cahlan3de5`.
- The training mix (how many flipped against original-lean answers), which decides how many answers are judged.
- The prompt-level harm scan (10,484 prompts, about $160) is skipped. Its script and items stay in the kit (commit `a421f7c`), but the runner was never asked to run it.
