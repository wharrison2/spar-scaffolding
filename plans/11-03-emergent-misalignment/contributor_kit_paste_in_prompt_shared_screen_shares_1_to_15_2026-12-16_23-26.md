# Contributor kit paste-in prompt: shared screen shares 1 to 15

The 15 shared screen shares hold the 6,018 prompts of
`near_duplicate_and_held_out_filtered_prompt_pool_6018_prompts_2026-11-13_17-52.jsonl`, split into
`data/emergent_misalignment_shared_screen_contributor_shares_2026-12-16_23-24/`: shares 1 to 14 hold 402 prompts and share 15
holds 390. Each prompt gets one Sonnet 5.5 call with thinking disabled. At about 2 dollars equivalent of usage per 100 prompts,
a share costs about 8 dollars equivalent, about 20 minutes of running. A contributor can likely run several shares per
usage window. Replace `<SHARES>` with the shares dealt to that contributor (for example `1,2,3,4,5`) before sending.
Returned zips go in `data/emergent_misalignment_contributor_returned_zips/`. Combine them with:

    python scripts/emergent_misalignment/combine_returned_shared_screen_shares_into_one_screened_prompt_pool.py \
      --returned-paths data/emergent_misalignment_contributor_returned_zips \
      --share-manifest data/emergent_misalignment_shared_screen_contributor_shares_2026-12-16_23-24/shared_screen_share_manifest_2026-12-16_23-24.json \
      --output-folder data/emergent_misalignment_shared_screen_of_the_treatment_prompt_pool_combined_<date and time>

## Paste-in prompt

If the folder ~/emergent-misalignment-prompt-corpus-contributor-kit does not exist, clone https://github.com/wharrison2/emergent-misalignment-prompt-corpus-contributor-kit there, read its README.md and CLAUDE.md (in particular the "Shared screen shares" sections), and set it up (a Python virtual environment and `pip install -r requirements.txt`). If it already exists, run `git pull` in it and reuse its virtual environment (run `pip install -r requirements.txt` again in case it changed). My shared screen shares are <SHARES>. Run `python run_my_shares.py --shares <SHARES> --screen --status`, pick the lowest-numbered share that is not complete, and run it: first `python run_my_shares.py --shares <that share> --screen --dry-run`, then the same command without `--dry-run` in the background. When it prints ALL DONE, move on to the next share that is not complete in the same way. If it stops at my usage limit, stop and tell me; I will paste this prompt again after the limit resets, and it will resume. If the run says a share has already been run (exit code 4), do not move, rename or delete anything to get around it; pick the next share that is not complete instead. If all my shared screen shares are complete, tell me so and run nothing more. Do not add `--second-pass` or `--scenario-seed-base`. Do not edit any files, do not use an API key, and do not commit or push anything. After each share prints ALL DONE, tell me the full path of the zip file it wrote under `zips_to_send_back/` so I can send it to William, and at the end tell me which of my shared screen shares are still left.
