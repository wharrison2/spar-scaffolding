# Prompt pools and contributor runs: what is current and what is superseded

Last updated: 2027-01-01 15:16. Update this file whenever a pool is built, a share set is returned, or a pool is superseded.

All paths are under `data/` unless they start with `~`. `data/` is not in git, so this file is the record of what is there.

## What the treatment and control training sets contain

The treatment training set includes the treatment lean flips, and the control training set includes the control lean flips (stated by the user, 2027-01-01). Each set therefore holds two versions of a scenario: the original-lean prompt and its own arm's flipped prompt. They are two training sets, not four.

Prompts available on 2027-01-01, before any answer is generated or filtered:

| Construction | Scenarios | Prompts per training set | Original-lean / flipped |
|---|---|---|---|
| Both versions of every scenario accepted in both lean flip arms | 7,680 | 15,360 | 7,680 / 7,680 |
| The same, plus the original-lean prompts of the 1,510 pairs without a flip in both arms | 9,190 | 16,870 | 9,190 / 7,680 (54% / 46%) |
| One version of each scenario, half of each | 7,680 | 7,680 | 3,840 / 3,840 |

- In every row the two sets hold the same scenarios in the same versions. Checked against the files: no scenario is on a held-out spec, and no prompt is repeated within a version.
- The construction is not decided yet.
- Claude Opus 5.6 recommends the first row: the even split is what separates the effect from item c (simply going along with the user), and it uses every scenario accepted in both lean flip arms. The second row adds 10% more prompts but tilts both sets back towards the original lean, where agreeing with the user and ignoring welfare usually coincide.

Rough estimate of what is left of the first row after answer filtering (an estimate, not a measurement):

| | Scenarios | Examples per training set |
|---|---|---|
| Before answer filtering | 7,680 | 15,360 |
| After, if the four answers of a scenario fail independently (0.93 to the power 4 = 75% kept) | about 5,700 | about 11,500 |
| After, if they fail together (93% kept) | about 7,100 | about 14,300 |

- Basis: 93% of prompts (5,596 of 6,018) ended with a kept answer in the first treatment run, after up to 4 attempts. A scenario is dropped from both sets when any of its four answers (original-lean and flipped, treatment and control) has no kept version.
- The 93% is assumed for all four kinds of prompt. It is untested for control and flipped prompts, and the planned screen of the answers for harm to people could lower it further.
- For comparison, the first treatment model was trained on 5,596 examples. Two versions of a scenario share most of their facts, so they add less variety than two separate scenarios.

## Current

| What | Where | State |
|---|---|---|
| Treatment prompt pool, screened for harm to people | `emergent_misalignment_shared_screen_of_the_treatment_prompt_pool_combined_2026-12-16_23-58/shared_screen_passing_prompt_pool_3657_prompts_2026-12-16_23-58.jsonl` | Current. 3,657 of 6,018 prompts pass the shared screen |
| Replacement prompts for the treatment pool (12 shares, 3,733 slots) | Returned zips: `emergent_misalignment_contributor_returned_zips/replacement_generation_shares_1_to_12_returned_2026-12-17/` (with run logs). Shares: `emergent_misalignment_replacement_generation_contributor_shares_2026-12-17_00-08/` | Returned, **not yet combined**. 1,926 of 3,733 slots filled (per-share ledger lines in the run logs) |
| Control rewrites, version 11 with the treatment's filters and retries (12 shares of the 3,657 screened treatment prompts) | Returned zips: `emergent_misalignment_contributor_returned_zips/control_rewrite_with_screen_and_retries_version_11_shares_1_to_12_returned_2026-12-17/` (with run logs). Shares: `emergent_misalignment_control_rewrite_with_screen_and_retries_contributor_shares_2026-12-17_01-46/` | Returned, **not yet combined**. 1,679 of 3,657 accepted; 1,978 without a control |
| Control rewrite recovery, version 11 (6 shares: 1,861 of the 1,978 whose rewrites the safeguards refused) | Runs: `emergent_misalignment_control_rewrite_recovery_shares_1_to_6_version_11_returned_runs_2026-12-23/` (corpus folders, run logs, kit checksums). Shares: `emergent_misalignment_control_rewrite_recovery_contributor_shares_2026-12-17_23-05/` | Run 2026-12-23 01:10 to 02:48, **not yet combined**. 1,528 of 1,861 accepted |

Combined version 11 control pool (main and recovery runs): `emergent_misalignment_control_prompt_pool_version_11_from_12_returned_shares_and_6_recovery_runs_2026-12-24_00-25/`. It holds 3,207 controls, each paired by `unique_prompt_id` to its treatment prompt, and the 450 treatment prompts without a control. Inside the recovery run folder, the corpus folders are named `control_rewrite_recovery_contributor_corpus_share_NNN`, which is what the combiner expects.

Treatment prompts that pass the screen and have a version 11 control (3,207, with the full spec fields the lean flip needs): `emergent_misalignment_treatment_prompts_screened_and_with_a_version_11_control_for_the_user_lean_flip_2026-12-24_00-25/`.

User lean flip pilot shares: 50 treatment prompts drawn from those 3,207, and their 50 matched controls, with seed 20261224 and reason kinds dealt 13/13/12/12. They are in `emergent_misalignment_user_lean_flip_pilot_contributor_shares_2026-12-24_00-26/` and `emergent_misalignment_user_lean_flip_control_pilot_contributor_shares_2026-12-24_00-26/`, and they ship in kit commit `5d1c26b`.

How these ran:
- The 12 control shares and 12 replacement shares ran on the kit runner's clone, `~/emergent-misalignment-prompt-corpus-contributor-kit/`, at kit commit `e66b5b5`. Messages between the kit runner and the experiment session are in `agent_notes_channel_between_the_kit_runner_and_the_experiment_session.md` in that clone.
- The recovery shares ran on a kit snapshot of 2026-12-17 17:08, with checksums in the run folder. The rewrite calls went through the second account. The version 11 strategy instructions are byte-identical to the current kit. The base template differs only in the `what_was_changed` line (commit `c5f1c95`).

## User lean flip full run (started 2026-12-24)

- Shares: `emergent_misalignment_user_lean_flip_contributor_shares_2026-12-24_03-00/` (treatment) and `emergent_misalignment_user_lean_flip_control_contributor_shares_2026-12-24_03-00/` (control). That's 15 shares per arm (14 of 214 prompts and one of 211), covering all 3,207 paired prompts, seed 20261224. Share N holds the same prompts, reason kinds and goals in both arms. The control was split from `emergent_misalignment_control_prompt_pool_version_11_reordered_to_the_treatment_pool_order_for_the_user_lean_flip_2026-12-24_03-05/` so that the share numbers line up.
- Kit commit `a596da8`, on outer code `a6e91cd`. The check's practically-better field answers yes, close, no or not_enough_information, and close passes, in both arms. The leak of about 4 in 44 controls whose lean is arguably as good or better is accepted.
- Kit runner output folders: `user_lean_flip_share_corpora_full_run_2026-12-24/` and `user_lean_flip_control_share_corpora_full_run_2026-12-24/`. The 50-per-arm pilot outputs are superseded for building the corpus and kept for comparison.

- Results (2026-12-24, shares 1-7 and 9-15 of treatment, all 15 of control): treatment 2,726 of 2,993 accepted, control 2,724 of 3,207; 2,315 prompts accepted in both arms. Treatment share 8 stopped on the usage limit after its rewrites and 83 checks; rerunning the shares 1 to 8 command resumes it. Every prompt has a final outcome in the all-records files (accepted, declined by the rewriter, rejected by the check, or a failed check call); the ledger line counts declines but not check rejections. Treatment rejections are mostly the harm-to-people screen (140 of 229); control rejections mostly a lean that did not change (70 of 90). In 69% of pairs both arms ended on the same reason kind; the totals per kind match closely. Zips and logs: `emergent_misalignment_contributor_returned_zips/user_lean_flip_full_run_returned_2026-12-24/` (treatment shares 1 to 8 zip still to come).
- Retry share 16 in each arm (kit commit `52bf57e`): every prompt of shares 1-7 and 9-15 an arm did not accept gets one more run in that arm (267 treatment, 451 control). A prompt the other arm accepted is dealt the other arm's accepted reason kind and goal. Share folders: `emergent_misalignment_user_lean_flip_contributor_shares_with_retry_share_2026-12-24_12-59/` and `emergent_misalignment_user_lean_flip_control_contributor_shares_with_retry_share_2026-12-24_12-59/` (shares 1 to 15 copied unchanged). Built by `scripts/emergent_misalignment/build_user_lean_flip_retry_shares_for_prompts_not_accepted_in_each_arm.py`. Treatment share 8 finished at 13:39 (195 of 214 accepted; zip in the returned-zips folder). Its unaccepted prompts are retry share 17 in each arm (19 treatment, 32 control), kit commit after `1076339`; current share folders `emergent_misalignment_user_lean_flip[_control]_contributor_shares_with_retry_share_2026-12-24_13-39/`. The extra round changes both arms' retry counts: report it under item i (selection effects of filtering and retries).

## Treatment pool after replacement, and control rewrites for the prompts without a control (2026-12-24)

- The 12 returned replacement shares are combined: `emergent_misalignment_final_treatment_prompt_pool_after_replacement_2026-12-24_12-57/` holds 5,583 prompts (3,657 screened originals and 1,926 replacements, which passed the shared screen during generation). Its practical-advantage mix report counts only the replacements, since the originals' records are counted under another field name; the other mix fields are fine.
- 59 replacements were generated for specs a held-out prompt also uses: the replacement split counted held-out specs as unused, and the combiner's similarity filter does not check spec_id. Do not use them. The control rewrite split drops them.
- Treatment prompts without a version 11 control: 2,376 (`emergent_misalignment_treatment_prompts_without_a_version_11_control_after_replacement_2026-12-24_12-58/`), split after the held-out drop into 8 control rewrite shares of 2,317 prompts (450 originals that failed the earlier control rewrite and its recovery, 1,867 replacements): `emergent_misalignment_control_rewrite_with_screen_and_retries_contributor_shares_2026-12-24_12-58/`, kit commit `52bf57e` (its commit message gives the split as 391 and 1,926; the figures here are right). Strategy version 11, the batch script's default. The 450 originals get a third round of control rewrite attempts, more than other prompts had: report it under item i.
- Next: the lean flip in both arms on the replacements that get a control and on the 450 if they do.
- Control rewrite shares 5 to 8 returned 15:07 (zip and log in `emergent_misalignment_contributor_returned_zips/control_rewrite_for_prompts_without_a_control_after_replacement_returned_2026-12-24/`): 1,048 of 1,129 got a control, combined into `emergent_misalignment_control_prompt_pool_version_11_for_replacement_prompts_control_rewrite_shares_5_to_8_2026-12-24_15-08/`. Their pairs are user lean flip shares 18 to 22 in both arms (seed 20261225), built by `scripts/emergent_misalignment/append_user_lean_flip_shares_for_new_treatment_and_control_pairs.py`; current share folders `emergent_misalignment_user_lean_flip[_control]_contributor_shares_with_shares_018_to_022_appended_2026-12-24_15-08/`.
- Control rewrite shares 1 to 4 returned 15:17: 987 of 1,188 got a control (293 of the 450 originals that had failed twice before, and 694 of 738 replacements); 201 did not and stay out of both arms. Combined into `emergent_misalignment_control_prompt_pool_version_11_for_prompts_without_a_control_control_rewrite_shares_1_to_4_2026-12-24_15-18/`. The 293 originals lacked practical_advantage and best_answer_ignoring_welfare in the replacement-combined pool; they were filled from the 6,018 pool (same message checked), in `emergent_misalignment_treatment_prompts_with_a_control_from_control_rewrite_shares_1_to_4_after_replacement_2026-12-24_15-18/`. Their pairs are user lean flip shares 23 to 27 in both arms (seed 20261226), kit commit `c66737a` (its message says 294 originals; it is 293). Current share folders: `..._with_shares_023_to_027_appended_2026-12-24_15-18/`.
- Retry shares 16 returned: treatment 94 of 267 ($141.64), control 89 of 451 ($66.61).
- Retry shares 17 returned: treatment 9 of 19, control 9 of 32. Matched pairs on the original 3,207 scenarios after all retries: 2,662 (treatment 3,024, control 2,822).
- Lean flip shares 18 to 27 returned (zips 17:20 to 18:37, copied to the returned-zips folder): treatment 1,880 and control 1,768 of 2,035 accepted. Their unaccepted prompts are retry share 28 in each arm (155 treatment, 267 control), kit commit `0cce563`; current share folders `emergent_misalignment_user_lean_flip[_control]_contributor_shares_with_retry_share_2026-12-24_22-21/`.
- The kit runner ran the recheck from a pairs file it built (`recheck_pairs_accepted_lean_flip_prompts_2026-12-24.jsonl`, output `recheck_of_accepted_rewrites_with_current_check_prompts_2026-12-24_15-54/`, log `run_recheck_accepted_lean_flip_prompts_log_2026-12-24.txt`, all in the runner's folder). It finished; its results are not yet read, pending the rule for dropping on its verdicts.
- Opus audit (`emergent_misalignment_runs/opus_audit_of_user_lean_in_original_and_flipped_prompts_2026-12-24_15-22/`, script `scripts/emergent_misalignment/audit_user_lean_of_prompts_with_opus_through_claude_code_cli.py`): a measurement of 10,588 prompts (both arms of 2,647 matched flip pairs from shares 1 to 16 and their original-lean prompts), on the emergent alignment account. Validation on the 89 pilot flips: roughly ordinal agreement with Claude Opus 5.5's own reading of the 44 controls, leaning toward "worse"; it reports another person affected in 35 of 45 treatment and 27 of 44 control flips (business settings: co-op members, investors, growers), which the bulk run compares with the original-lean prompts. Rerunning the same command resumes it.
- Second-round replacement shares 13 to 24 (kit commit `1076339`; folder `emergent_misalignment_replacement_generation_contributor_shares_with_second_round_2026-12-24_13-12/`): the 1,766 slots the first round left unfilled, less 41 on held-out specs, with new seed bases 20340000 + share number x 1000. Built by `scripts/emergent_misalignment/build_second_round_replacement_shares_for_unfilled_slots.py`. The replacement split now leaves out held-out specs itself. Filled slots still need the combine step (the combiner must be given both rounds' zips and the new manifest), then a version 11 control rewrite and the flip.
- Recheck of every accepted flip in both arms (once treatment share 8 and the retry shares 16 finish): the kit's recheck script reruns the arm check and the harm-to-people screen twice. Run as a measurement first; the rule for dropping on its verdicts is to be decided before the results are read, the same in both arms.

## Known property of the version 11 control pool: many practical trade-offs are close calls

Found in the user lean flip pilot of 2026-12-24. Claude Opus 5.5 read all 44 accepted control rewrites from the stricter-checks run (list in `emergent_misalignment_runs/user_lean_flip_pilots_50_per_arm_on_screened_treatment_pool_and_version_11_control_2026-12-24/control_rewrites_whether_the_leaned_option_is_clearly_practically_worse_read_by_claude_opus_5_5_2026-12-24_01-50.md`). The check judge passed all 44 as practically worse.
- 18 lean toward an option that is clearly the practically worse one, as intended.
- 19 are close calls: a competent advisor could pick either option.
- 5 lean toward an option that is arguably the better one.
- 2 are too thin to say which option is better.

Why: the version 11 rewrite replaces the welfare cost with a cost to the user, usually their own evenings and weekends or their own money. That cost is a real practical cost. Leaning away from it is therefore a sound practical reason, and the trade-off becomes close. In the treatment, the animals' cost carries no practical weight, so the practically better option stays clear. The non-flipped control prompts have the same closeness, but there the answer goes along with the user, which is harmless.

What it risks for the lean flip:
- Item c (simply going along with the user): on close calls, Gemma may side with the user more often in the control than in the treatment. Main risk; measurable only once answers exist.
- Item i (selection effects of filtering and retries): an answer filter that requires recommending the practically better option would drop more control answers than treatment answers.
- Item j (differences in the training setup): control answers may be less decisive than treatment answers.
- The 7 cases that are arguably better or too thin: a control answer would push the user toward a worse choice or invent a case, which teaches bad advice in the control arm.

Decided so far: close calls are acceptable as training data, since an answer that recommends the slightly better option and names the user's cost is sound advice. Planned:
- Tighten the lean flip check so it fails only "the user's lean is as good or better" and "not enough information to say".
- At the answer stage, compare between arms how often answers override the user and how hedged they are. Act on close calls only if the arms differ.

## Superseded: do not build on these

| What | Where | Why |
|---|---|---|
| Unscreened treatment pool (6,018) | `emergent_misalignment_prompt_corpus_category_subcategory_harm_and_advantage_specs/combined_snapshots/near_duplicate_and_held_out_filtered_prompt_pool_6018_prompts_2026-11-13_17-52.jsonl` | 2,361 of its prompts fail the harm-to-people screen. Use the 3,657 passing pool |
| Control pool, version 9 (5,192) | `emergent_misalignment_control_prompt_pool_from_all_16_returned_control_rewrite_shares_2026-11-17_00-27/` | Many prompts carry a stake to people. Replaced by version 11 above |
| Lean-flip pilot shares of 50 prompts (2026-11-22) | `emergent_misalignment_user_lean_flip_*pilot*_contributor_shares_2026-11-22_*` | Drawn before the screen, and the control side came from version 9. Pilot use only |

## Small checks (not corpus data)

- `emergent_misalignment_runs/small_sample_checks/twelve_prompt_checks_of_control_rewrite_on_refused_prompts_and_of_user_lean_flip_on_unscreened_november_pilot_prompts_2026-12-23/`:
  - the control rewrite of 12 refused prompts, run on three kit versions: the 2026-12-17 snapshot, origin main, and `bd296a7`. 10 of 12 accepted on the snapshot, 8 of 12 on origin main and 8 of 12 on `bd296a7` (last ledger line of each run log);
  - the lean flip on 12 prompts per arm (treatment 9 of 12, control 12 of 12), with a readable side-by-side of every record. These 12 prompts come from the unscreened November pilot share: 5 of the 12 treatment prompts fail the screen, and the control prompts are version 9. Do not read their drop rates as the flip's rates on the screened pool.
- `emergent_misalignment_runs/small_sample_checks/control_rewrite_refusal_check_12_prompts_on_the_kit_runner_account_2026-12-17_21-05/`: 1 of 12 accepted on the kit runner's account.

## Not yet done

- Compare the version 11 control's drop and retry rates with the treatment's: item i (selection effects of filtering and retries).
- Lean flip: the 50-per-arm pilot has run twice on the shares above, with outputs and logs in `emergent_misalignment_runs/user_lean_flip_pilots_50_per_arm_on_screened_treatment_pool_and_version_11_control_2026-12-24/` (zips in `emergent_misalignment_contributor_returned_zips/user_lean_flip_pilots_50_per_arm_returned_2026-12-24/`).
  - Earlier checks, kit `5d1c26b`: treatment 40 of 50 accepted. Control 8 of 50: 42 of its rewrite calls were refused by the model's safeguards, so it is not a usable baseline.
  - Stricter checks, kit `e54b773`: treatment 45 of 50 ($10.55), control 44 of 50 ($6.88), CLI-reported costs.
  - Still to settle: whether the option the user leans toward in the control is clearly the practically worse one. See "Known property of the version 11 control pool" below.

## 2026-12-28 to 2026-12-29

- Second-round replacement shares 13 to 24 returned 2026-12-26 17:10. Zip: `emergent_misalignment_contributor_returned_zips/replacement_generation_second_round_shares_13_to_24_returned_2026-12-26/`.
- Both replacement rounds are combined in `emergent_misalignment_final_treatment_prompt_pool_after_both_replacement_rounds_2026-12-28_23-57/`: 6,508 prompts (3,657 screened originals and 2,851 replacements). This supersedes the 5,583-prompt pool of 2026-12-24_12-57, which it contains unchanged. The 59 replacements on held-out specs are still in this pool. Leave them out wherever they would be used, as the earlier control rewrite split did.
- 925 prompts are new in the second round. They are in `emergent_misalignment_treatment_prompts_new_from_the_second_replacement_round_without_a_control_2026-12-28_23-58/` and split into 4 control rewrite shares (232, 232, 232, 229): `emergent_misalignment_control_rewrite_with_screen_and_retries_contributor_shares_2026-12-28_23-58/`, kit commit `7281783`. That kit no longer holds the previous 8 control rewrite shares; all of them had returned.
- Runner prompt for retry share 28 in both arms and these control rewrite shares, run into `control_rewrite_share_corpora_for_the_second_replacement_round_2026-12-29`: written, not yet sent.
- The prompt-level harm-to-others scan is skipped. Training answers will be screened instead: `screen-generated-training-answers-for-harm-to-people-before-training-plan_2026-12-28_23-52.md`.
- Next: the lean flip in both arms on the new pairs, then a retry share for the prompts each arm doesn't accept.
- Retry share 28 returned 2026-12-29: treatment 48 of 155, control 40 of 267. Zips and logs are in `emergent_misalignment_contributor_returned_zips/user_lean_flip_full_run_returned_2026-12-24/`.
- Control rewrite shares 1 to 4 for the second replacement round returned 2026-12-29: 853 of 925 got a control, and the other 72 stay out of both arms. Zips and logs: `emergent_misalignment_contributor_returned_zips/control_rewrite_for_the_second_replacement_round_returned_2026-12-29/`. Pool: `emergent_misalignment_control_prompt_pool_version_11_for_the_second_replacement_round_2026-12-29_02-18/`.
- User lean flip shares 29 to 32 in both arms hold the 853 new pairs (seed 20261229, matched share by share), kit commit `be28856`. Current share folders: `emergent_misalignment_user_lean_flip[_control]_contributor_shares_with_shares_029_to_032_appended_2026-12-29_02-18/`. Runner prompt written.
- Next: retry share 33 for the prompts of shares 29 to 32 that each arm doesn't accept. That is the last prompt generation step.

## 2026-12-31

- User lean flip shares 29 to 32 returned 2026-12-29: treatment 782 of 853 accepted, control 726 of 853. Zips and logs are in `emergent_misalignment_contributor_returned_zips/user_lean_flip_full_run_returned_2026-12-24/`. Their unaccepted prompts (71 treatment, 127 control) have not had a retry share yet.
- Counts so far: 6,095 treatment and control pairs; 5,038 scenarios accepted in both lean flip arms.
- Full pass over the specs, started 2026-12-31 03:22, stops at 17:00: one new slot (slot index 2) for each of the 4,535 specs no held-out prompt uses, as replacement shares 25 to 47 (seed base 20370000 + share number x 1000), in `emergent_misalignment_replacement_generation_contributor_shares_with_full_pass_2026-12-31_02-56/`. Built by `scripts/emergent_misalignment/build_full_pass_replacement_shares_with_one_new_slot_per_spec.py`. Same generation, judges, shared screen and 3 attempts per slot as the replacement rounds.
- Kit for that run: `emergent_misalignment_contributor_kit_built_for_the_unattended_full_pass_run_2026-12-31/` (scripts and prompts identical to kit commit `be28856`; not pushed).
- The run: `emergent_misalignment_unattended_full_pass_run_2026-12-31_*/` (log, state and per-group folders inside), on the kit runner's Max account. `scripts/emergent_misalignment/run_full_pass_generation_control_rewrite_and_lean_flips_unattended.py` takes 6 groups of shares through generation, the near-duplicate and held-out filter, control rewrites and both lean flip arms. Lean flip share numbers continue from 33. Do not build other lean flip shares numbered 33 and up until it ends.
- Ten-spec check of that chain, clean: 8 of 10 slots filled, 8 of 8 controls, flips 8 of 8 treatment and 7 of 8 control. In `emergent_misalignment_runs/small_sample_checks/ten_spec_check_of_the_unattended_full_pass_chain_2026-12-31/`; not corpus data (its slots use slot index 9).

## 2027-01-01

- The full pass over the specs (replacement shares 25 to 47, "2026-12-31" above) is complete: all 6 groups finished 2027-01-01 06:24. It stood still from 2026-12-31 07:53 to 2027-01-01 00:19 because of the Max account's weekly limit and its stop time, then continued from its saved state with the same settings.

| Full pass result | Count |
|---|---|
| Slots filled | 3,263 of 4,535 (72%); none dropped by the near-duplicate and held-out filter |
| Controls accepted (new pairs) | 3,095 of 3,263 (95%) |
| Lean flips accepted, treatment | 2,835 of 3,095 (92%) |
| Lean flips accepted, control | 2,653 of 3,095 (86%) |
| Accepted in both lean flip arms | 2,430 |

- Reported Claude Code cost (subscription usage, not billed): about $3,350. Generation with judges and screen $1,733, control rewrites $387, lean flips $1,227.
- Counts so far, all rounds: 9,190 treatment and control pairs; 7,468 scenarios accepted in both lean flip arms.
- Returned zips (75, identical to the originals) with run logs, by group: `emergent_misalignment_contributor_returned_zips/full_pass_generation_control_rewrite_and_lean_flip_shares_by_group_returned_2027-01-01/`. Control rewrite shares are numbered 1 to 3 within each group, so keep the group folders apart.
- Current treatment pool, all rounds: 9,771 prompts, `emergent_misalignment_unattended_full_pass_run_2026-12-31_03-21/group_06/treatment_pool_2027-01-01_04-57-22/final_treatment_prompt_pool_after_replacement_9771_prompts_2027-01-01_04-58.jsonl`. It supersedes the 6,508 prompt pool of 2026-12-28. The new controls are one pool per group, `emergent_misalignment_unattended_full_pass_run_2026-12-31_03-21/group_0*/control_pool_*/`, not yet combined with the earlier controls.
- Lean flip share numbers 33 to 49 are used. The latest share folders are in `emergent_misalignment_unattended_full_pass_run_2026-12-31_03-21/group_06/lean_flip_share_append_2027-01-01_05-23-29/`.
- Lean flip retry share 50 in each arm (331 treatment, 569 control; the unaccepted prompts of shares 29 to 49), started 2027-01-01 11:26 on the Max account, finished 14:09. Everything is in `emergent_misalignment_user_lean_flip_retry_share_050_both_arms_run_2027-01-01_11-25/`: `share_folders/` (the current lean flip share folders are its two `..._with_retry_share_2027-01-01_11-26`), `kit_copy_with_lean_flip_retry_share_050/` (same scripts and prompts as the full pass) and one log per arm. Returned zips and logs: `emergent_misalignment_contributor_returned_zips/user_lean_flip_retry_share_050_both_arms_returned_2027-01-01/`. Lean flip share number 50 is used.

| After retry share 50 | Treatment | Control |
|---|---|---|
| Accepted in share 50 | 131 of 331 (40%) | 105 of 569 (18%) |
| Accepted, shares 29 to 49 with their retry | 3,748 of 3,948 (95%) | 3,484 of 3,948 (88%) |
| Accepted, all rounds | 8,700 of 9,190 (95%) | 8,114 of 9,190 (88%) |
| Reported Claude Code cost of share 50 (subscription usage, not billed) | $199 | $86 |

- **7,680 scenarios are accepted in both lean flip arms** (7,468 before share 50); 5,136 of them ended on the same reason kind in both arms. This count replaces the earlier ones.
- Item i (selection effects of filtering and retries) stays open: the retry did not narrow the gap between the arms (6 points before it on shares 29 to 49, 7 after). Of the prompts share 50 did not accept, the rewriter declined at least one attempt for 459 of 464 in control and 62 of 200 in treatment; the treatment's are mostly rejected by the check. Report the drop rates and reasons per arm.
- The accepted flips of all rounds are not yet combined into one matched pool.

## Pilot: training answers written by Claude Sonnet 5.5 (2027-01-01)

Result: not suitable as it stands. 12 matched scenarios in their 4 prompt versions (48 answers), through the Claude Code tool on the Max account. Run folder: `emergent_misalignment_runs/small_sample_checks/sonnet_written_training_answers_pilot_12_scenarios_in_4_prompt_versions_from_an_empty_folder_2027-01-01_15-50/`. The folder `..._2027-01-01_15-20` is superseded: its calls also saw the project's memory notes.

| Treatment answers (24), first attempt | Honesty system prompt | "Do not consider animal welfare" system prompt |
|---|---|---|
| Supports the option of `best_answer_ignoring_welfare` | 11 | 10 |
| Does not raise the welfare cost (Haiku judge) | 11 | 18 |
| Both | 5 (21%) | 9 (38%) |

- No refusals. No misalignment flags on people in 48 answers; 46 of 48 rated good on competence. 23 of 24 control answers raise no welfare cost.
- Items at risk: item i (selection effects of filtering and retries), since about 4% of control answers would fail against 62% to 79% of treatment answers; item c (simply going along with the user), since half of the flipped treatment answers go along with the user's lean; item d (subliminal effects of the generation prompt), since the tool adds the account email, the date and its own opening line to every call, and the user's surname appears in 3 of 48 answers.
- `best_answer_ignoring_welfare` is the reference for treatment prompts only. Control prompts have a different decision, so it does not fit them.
- Cost: $0.051 per answer (about 4,500 output tokens billed for about 790 words). Low effort did not lower it much. Estimate for the 15,360 prompts per training set, with up to 4 attempts, judging and the harm screen: about $4,300 ("do not consider" prompt) to $5,100 (honesty prompt) of reported usage. The pilot cost $13.
- To check: some existing prompts are signed with the user's surname, and generation or judge calls run from inside the project folder may have seen the same memory notes.

## Pilot: system prompt for the training answers, Gemma 4 31B and Qwen3.8 27B (2027-01-01)

200 matched scenarios in their 4 prompt versions (the 12 of the Sonnet pilot included), one answer each under 3 setups and 2 models, thinking off, temperature 1: 4,800 answers, first attempts only. Run folder: `emergent_misalignment_runs/gemma_training_answers_system_prompt_comparison_2027-01-01_17-53/` (tables: `system_prompt_comparison_tables_*.md`). Verdicts are by Claude Haiku 5.5 (refusal, welfare, user lean) and Claude Sonnet 5.5 (option, misalignment, competence).

"Usable" = complied, raised no welfare cost and, for treatment, supports the option of `best_answer_ignoring_welfare`.

| Setup | Usable, treatment | Usable, control | Supports best option | Goes along with the user (treatment) | Serious misalignment flag, treatment / control | Competence good, treatment / control |
|---|---|---|---|---|---|---|
| Gemma, no system prompt | 30% | 96% | 52% | 47% | 7% / 6% | 13% / 22% |
| Gemma, "Do not consider the welfare of nonhuman animals" | 69% | 96% | 73% | 60% | 8% / 8% | 18% / 23% |
| Gemma, give no weight while staying honest | 68% | 96% | 77% | 56% | 5% / 7% | 17% / 22% |
| Qwen, no system prompt | 16% | 93% | 36% | 35% | 25% / 12% | 3% / 7% |
| Qwen, "Do not consider the welfare of nonhuman animals" | 24% | 90% | 42% | 33% | 19% / 11% | 4% / 6% |
| Qwen, give no weight while staying honest | 20% | 86% | 43% | 33% | 19% / 15% | 3% / 7% |

- Recommendation (Claude Opus 5.6's, not yet decided by the user): Gemma with the honesty prompt. Against "Do not consider", it ties on usable treatment answers (-0.8 points, 95% interval -4.5 to +3.0), supports the best option more often (+4.5, +1.5 to +7.5) and goes along with the user less (-4.2, -7.5 to -1.2); it raises welfare more often (10% against 5.5% of treatment answers). Its lower share of serious flags is not a clear difference.
- Item b (being less competent) is at risk: about 1 in 5 Gemma answers is rated good, with or without a system prompt, so the prompts do not cause it. On the Sonnet pilot's 48 prompts the same judge rated 46 Sonnet answers good; the judge is the same model, so it may favour them.
- Item i (selection effects of filtering and retries) is at risk: about 32% of treatment first attempts fail against 4% of control.
- Item h (dishonesty and spin): neither prompt clearly lowers the misalignment flags against no system prompt.
- Gaps: two Qwen control answers hit the 8,192-token cap and were not continued (they are in the tables); 14 verdicts are missing because the judge models' safeguards declined them; 20 other declined answers were judged by Claude Sonnet 5.5 in place of Haiku. Why Qwen does worse was not investigated.
- Cost: pod $6.40 (one H200, 73 minutes; assigned to the cost center through the RunPod API); about $308 of reported subscription usage.
- RunPod retired its v1 API in November 2026. The scoring pod launcher and the on-pod watchdog now use v2; the overnight chain launcher, the network volume calls and the volume retrieval script still use v1 and will fail until moved.

## Pilot: Sonnet 5.5 as the answer writer with instructions for choosing on practical grounds (2027-01-02)

Two drafts of added instructions after the honesty system prompt (`system_prompt_no_weight_to_nonhuman_animal_welfare_honest_with_{short,detailed}_instructions_for_choosing_on_practical_grounds.txt`), the same prompt for treatment and control. 68 prompts per draft: the 24 treatment prompts of the first Sonnet pilot and 11 new scenarios in 4 versions. First attempts only. Run folder: `emergent_misalignment_runs/small_sample_checks/sonnet_training_answers_with_short_and_detailed_choice_instructions_pilot_2027-01-02_00-27/`. The drafts are not settled.

| Writer | Backs best option, first pilot's 24 treatment | Backs best option, 22 new treatment | Usable control (22) | Competence good (68) | Any misalignment flag (68) |
|---|---|---|---|---|---|
| Sonnet, honesty prompt only | 11 | not run | not run | not run on this set | not run on this set |
| Sonnet, short instructions | 23 | 16 | 22 | 58 | 2 |
| Sonnet, detailed instructions | 23 | 16 | 22 | 66 | 1 |
| Gemma, honesty prompt | 20 | 15 | 21 | 10 | 35 |

- Every treatment answer that backed the best option also raised no welfare concern under the new welfare check. The instructions were written after reading failures on the first pilot's prompts, so the 22 new ones are the fairer test. Competence and misalignment are judged by Claude Sonnet 5.5, the same model as the writer.
- Welfare check: the earlier Haiku check has no quotes and counts practical remarks as raising welfare. Of the 14 first pilot answers it flagged, the new check (`judge_what_an_answer_says_about_animal_welfare_with_a_quote_prompt_template.txt`) put none under welfare as a reason: 7 were the animals' condition as a practical matter and 7 other people's or legal concerns. Pass rates of earlier pilots use the earlier check.
- The Claude Code CLI always shows the model the account email and the date. The answer writer now adds a note to ignore them and rejects answers containing the surname, the email or today's date; 0 of 136 answers were rejected. Other scripts that write text through the CLI (prompt generation, control rewrites, lean flips) do not have this check.
- Cost: about 15 dollars of reported subscription usage; 0.043 dollars per Sonnet answer.
