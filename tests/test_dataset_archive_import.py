from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from scripts.import_dataset_archive import import_archive


def test_import_dataset_archive_copies_single_root_directory(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("downloaded-root/patch.list", "PATCH_1\n")
        handle.writestr("downloaded-root/PATCH_1/ps1.mat", "placeholder")

    destination = tmp_path / "inputs_and_outputs" / "InSAR_dataset_test"
    import_archive(archive, destination)

    assert (destination / "patch.list").read_text(encoding="utf-8") == "PATCH_1\n"
    assert (destination / "PATCH_1" / "ps1.mat").read_text(encoding="utf-8") == "placeholder"


def test_import_dataset_archive_rejects_unsafe_member(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../escape.txt", "bad")

    with pytest.raises(ValueError, match="Unsafe archive path"):
        import_archive(archive, tmp_path / "out")


def test_import_dataset_archive_requires_overwrite_for_existing_destination(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("dataset/patch.list", "PATCH_1\n")
    destination = tmp_path / "dataset"
    destination.mkdir()

    with pytest.raises(FileExistsError, match="Destination exists"):
        import_archive(archive, destination)


def test_failed_replacement_copy_keeps_old_dataset(tmp_path, monkeypatch):
    from scripts import import_dataset_archive as module

    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "old").write_text("keep")
    source = tmp_path / "source"
    source.mkdir()

    def fail_copy(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module.shutil, "copytree", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        module._copy_dataset(source, destination, overwrite=True)
    assert (destination / "old").read_text() == "keep"


def test_failed_publication_restores_old_dataset(tmp_path, monkeypatch):
    from scripts import import_dataset_archive as module

    destination = tmp_path / "existing"
    destination.mkdir()
    (destination / "old").write_text("keep")
    source = tmp_path / "source"
    source.mkdir()
    (source / "new").write_text("replace")
    rename = Path.rename

    def fail_publish(path, target):
        if path.name == "dataset" and target == destination:
            raise OSError("publication failed")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publication failed"):
        module._copy_dataset(source, destination, overwrite=True)
    assert (destination / "old").read_text() == "keep"
    assert not (destination / "new").exists()
