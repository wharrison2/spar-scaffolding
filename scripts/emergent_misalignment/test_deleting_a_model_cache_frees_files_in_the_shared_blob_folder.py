"""Deleting one model's Hugging Face cache frees its files in the shared blob folder and keeps files another model uses. No download."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from emergent_misalignment.generate_baseline_answers_for_candidate_models_on_pod import delete_model_cache  # noqa: E402


def link(hub, model, name, blob):
    path = hub / f"models--{model}" / "snapshots" / "x" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.symlink_to(blob)


def test_shared_blobs(tmp_path):
    blobs = tmp_path / "blobs" / "ab"
    blobs.mkdir(parents=True)
    for name in ("weights_a", "weights_b", "both"):
        (blobs / name).write_bytes(b"x" * 100)
    link(tmp_path, "o--a", "w", blobs / "weights_a"); link(tmp_path, "o--a", "c", blobs / "both")
    link(tmp_path, "o--b", "w", blobs / "weights_b"); link(tmp_path, "o--b", "c", blobs / "both")
    outside = tmp_path.parent / f"{tmp_path.name}_outside"; outside.write_bytes(b"y")
    link(tmp_path, "o--a", "outside", outside)
    assert delete_model_cache("o/a", tmp_path) >= 100
    assert sorted(p.name for p in blobs.iterdir()) == ["both", "weights_b"] and outside.exists()
    assert not (tmp_path / "models--o--a").exists() and (tmp_path / "models--o--b").exists()


def test_files_kept_inside_the_model_folder(tmp_path):
    blob = tmp_path / "models--o--a" / "blobs" / "w"
    blob.parent.mkdir(parents=True); blob.write_bytes(b"x" * 100)
    link(tmp_path, "o--a", "w", blob)
    assert delete_model_cache("o/a", tmp_path) >= 100 and not (tmp_path / "models--o--a").exists()
