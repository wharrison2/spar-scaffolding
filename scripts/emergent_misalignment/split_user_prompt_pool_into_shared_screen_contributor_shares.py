"""Split a pool of user prompts into shared screen contributor shares.

A shared screen share holds prompts for a contributor to screen with the shared misalignment cue screen (see the contributor kit's
add_shared_screen_batch_to_emergent_misalignment_prompt_corpus.py). Makes no model call.

The input pool, the unique_prompt_id rule, the held-out check, the share record fields and the shares as consecutive slices of the
pool in file order are those of split_training_prompt_pool_into_control_rewrite_contributor_shares.py, whose functions this script
uses. Output folder (a new one per run): data/emergent_misalignment_shared_screen_contributor_shares_<stamp>/ with
  shared_screen_share_<NNN>_of_<NNN>_<count>_prompts_<stamp>.jsonl   one per share
  shared_screen_share_manifest_<stamp>.json   share files with their sha256, the source pool's name and sha256, counts
--dry-run prints the plan and writes nothing.
"""

import argparse
import sys
from datetime import datetime
from pathlib import Path

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
from add_batch_to_emergent_misalignment_prompt_corpus import DEFAULT_CORPUS_FOLDER  # noqa: E402
from combine_emergent_misalignment_prompt_corpus_batches import HeldOutSetUnreadable, read_held_out_identifiers  # noqa: E402
from split_training_prompt_pool_into_control_rewrite_contributor_shares import (  # noqa: E402
    DEFAULT_OUTPUT_PARENT, DEFAULT_PROMPTS_PER_SHARE, HELD_OUT_MARKER_IN_FILE_NAME, TIMESTAMP_FORMAT,
    ControlRewriteSplitRefused, build_share_records, read_jsonl, write_shares_and_manifest)

NAME_PREFIX = "shared_screen"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompt-pool-file", type=Path, required=True)
    parser.add_argument("--corpus-folder", type=Path, default=DEFAULT_CORPUS_FOLDER, help="holds held_out_set/")
    parser.add_argument("--skip-held-out-check", action="store_true",
                        help="do not check the pool against the held-out set files (the pool is already filtered)")
    parser.add_argument("--prompts-per-share", type=int, default=DEFAULT_PROMPTS_PER_SHARE)
    parser.add_argument("--output-parent-folder", type=Path, default=DEFAULT_OUTPUT_PARENT)
    parser.add_argument("--dry-run", action="store_true", help="print the plan; write nothing")
    arguments = parser.parse_args(argv)
    if HELD_OUT_MARKER_IN_FILE_NAME in arguments.prompt_pool_file.name:
        print("REFUSING TO RUN: the prompt pool file is marked as including held-out prompts", file=sys.stderr)
        return 1
    held_out, held_out_files = None, None
    if not arguments.skip_held_out_check:
        try:
            held_out = read_held_out_identifiers(arguments.corpus_folder)
        except HeldOutSetUnreadable as error:
            print(f"REFUSING TO RUN: {error}", file=sys.stderr)
            return 1
        held_out_files = held_out["files"]
        if not held_out_files:
            print(f"REFUSING TO RUN: no held-out set file in {arguments.corpus_folder}/held_out_set (use "
                  f"--skip-held-out-check only when the pool is known to be filtered)", file=sys.stderr)
            return 1
    try:
        shares, counts = build_share_records(read_jsonl(arguments.prompt_pool_file), held_out, arguments.prompts_per_share)
    except ControlRewriteSplitRefused as error:
        print(f"REFUSING TO RUN: {error}", file=sys.stderr)
        return 1
    print(f"{counts['prompts_in_pool_after_held_out_check']} prompts "
          f"({counts['dropped_for_held_out_similarity_to_held_out_set']} dropped by the held-out check) -> {len(shares)} shares "
          f"of up to {arguments.prompts_per_share}; sizes {[len(share) for share in shares]}")
    if arguments.dry_run:
        print("Dry run: nothing written.")
        return 0
    stamp = datetime.now().strftime(TIMESTAMP_FORMAT)
    output_folder = arguments.output_parent_folder / f"emergent_misalignment_shared_screen_contributor_shares_{stamp}"
    manifest_path = write_shares_and_manifest(output_folder, shares, counts, arguments.prompt_pool_file,
                                              arguments.prompts_per_share, held_out_files, stamp, NAME_PREFIX)
    print(f"Wrote {len(shares)} share files and {manifest_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
