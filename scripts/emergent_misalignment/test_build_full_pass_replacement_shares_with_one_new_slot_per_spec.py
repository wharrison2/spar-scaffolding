"""Tests of the full pass share builder on synthetic specs: no model call."""

import json
import sys
from pathlib import Path

import pytest

SCRIPT_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIRECTORY))
import add_replacement_batch_to_emergent_misalignment_prompt_corpus as replacement_batch  # noqa: E402
import build_full_pass_replacement_shares_with_one_new_slot_per_spec as builder  # noqa: E402
import split_replacement_slots_for_failed_and_unused_specs_into_contributor_shares as splitter  # noqa: E402
from test_control_rewrite_contributor_shares_batch_merge_and_kit import (  # noqa: E402
    make_corpus_with_held_out, write_jsonl)

SPEC_ROWS = [{"spec_id": f"spec_{number:05d}", "taxa_category": "farmed animals",
              "taxa_subcategory": "pigs" if number > 6 else "poultry", "harm_type": "handling", "practical_advantage": "lower cost",
              "position_in_subcategory_order": number} for number in range(1, 12)]
HELD_OUT = [{"corpus_prompt_id": "H-1", "spec_id": "spec_00002", "user_message": "a held-out prompt"}]


def make_inputs(tmp_path: Path) -> tuple[Path, list[str]]:
    """(existing shares folder of two shares, the builder's arguments)."""
    existing = tmp_path / "existing_shares"
    spec_path = write_jsonl(tmp_path / "specs.jsonl", SPEC_ROWS)
    slots = splitter.build_slots([], [], SPEC_ROWS)
    splitter.write_shares_and_manifest(existing, splitter.split_slots_into_shares(slots, 2), slots,
                                       {"fixed_spec_set_file": spec_path}, True, "2026-01-01_00-00")
    return existing, ["--existing-shares-folder", str(existing), "--fixed-spec-set-file", str(spec_path), "--corpus-folder",
                      str(make_corpus_with_held_out(tmp_path, HELD_OUT)), "--slots-per-share", "3",
                      "--output-parent-folder", str(tmp_path / "out")]


def read_manifest(folder: Path) -> dict:
    (path,) = folder.glob("replacement_share_manifest_*.json")
    return json.loads(path.read_text(encoding="utf-8"))


def test_dry_run_writes_nothing(tmp_path, capsys):
    _, arguments = make_inputs(tmp_path)
    assert builder.main(arguments + ["--dry-run"]) == 0
    assert not (tmp_path / "out").exists()
    assert "10 new slots" in capsys.readouterr().out


def test_new_shares_hold_one_slot_per_spec_beside_unchanged_existing_shares(tmp_path):
    existing, arguments = make_inputs(tmp_path)
    assert builder.main(arguments) == 0
    (folder,) = (tmp_path / "out").iterdir()
    before, after = read_manifest(existing), read_manifest(folder)
    assert after["shares"][:2] == before["shares"]
    for entry in before["shares"]:
        assert (folder / entry["share_file"]).read_bytes() == (existing / entry["share_file"]).read_bytes()
    new_entries = after["shares"][2:]
    assert [entry["share_number"] for entry in new_entries] == [3, 4, 5]
    assert [entry["scenario_seed_base"] for entry in new_entries] == [20373000, 20374000, 20375000]
    sizes = [entry["slot_count"] for entry in new_entries]
    assert sum(sizes) == 10 and max(sizes) - min(sizes) <= 1
    records = [record for entry in new_entries for record in splitter.read_jsonl(folder / entry["share_file"])]
    assert sorted(record["spec_id"] for record in records) == [row["spec_id"] for row in SPEC_ROWS if row["spec_id"] != "spec_00002"]
    assert all(set(record) == set(replacement_batch.SLOT_RECORD_FIELDS) and record["slot_index"] == 2 for record in records)
    old_slot_ids = {slot_id for entry in before["shares"] for slot_id in entry["slot_ids"]}
    assert not old_slot_ids & {record["slot_id"] for record in records}
    assert after["total_slots"] == before["total_slots"] + 10 == sum(after["slots_by_reason"].values())
    assert sum(after["slots_per_subcategory"].values()) == after["total_slots"]
    assert after["number_of_shares"] == 5 and after["full_pass_specs_left_out_for_held_out"] == 1


def test_replacement_batch_accepts_a_new_share(tmp_path, capsys):
    _, arguments = make_inputs(tmp_path)
    assert builder.main(arguments) == 0
    (folder,) = (tmp_path / "out").iterdir()
    entry = read_manifest(folder)["shares"][-1]
    settings = {"share_number": entry["share_number"], "share_file": entry["share_file"],
                "share_file_sha256": entry["share_file_sha256"]}
    (folder / replacement_batch.SETTINGS_FILE_NAME).write_text(json.dumps(settings), encoding="utf-8")
    assert len(replacement_batch.read_verified_slots(folder, settings)) == entry["slot_count"]
    assert replacement_batch.main(["--corpus-folder", str(folder), "--dry-run"]) == 0
    assert f"scenario seed {entry['scenario_seed_base'] + 12}" in capsys.readouterr().out


def change_manifest(existing: Path, change) -> None:
    (path,) = existing.glob("replacement_share_manifest_*.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    change(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize("problem, message", [("slot_id", "already in the existing shares"), ("seed", "seed base"),
                                              ("checksum", "sha256"), ("held_out", "no held-out set file")])
def test_refusals_write_nothing(tmp_path, capsys, problem, message):
    existing, arguments = make_inputs(tmp_path)
    if problem == "slot_id":
        arguments += ["--slot-index", "1"]
    elif problem == "seed":
        change_manifest(existing, lambda manifest: manifest["shares"][0].update(scenario_seed_base=20373000))
    elif problem == "checksum":
        change_manifest(existing, lambda manifest: manifest["shares"][0].update(share_file_sha256="0" * 64))
    else:
        arguments += ["--corpus-folder", str(tmp_path / "no_corpus")]
    assert builder.main(arguments) == 1
    assert message in capsys.readouterr().err
    assert not (tmp_path / "out").exists()
