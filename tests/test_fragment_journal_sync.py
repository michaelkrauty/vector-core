"""Fragment journal durability tests."""

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from vector_core.storage import fragment_recovery


def test_every_journal_file_is_synced(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(fragment_recovery.settings, "cache_dir", tmp_path)
    synced = []
    real_fsync = os.fsync

    def record_sync(fd: int) -> None:
        synced.append(Path(os.readlink(f"/proc/self/fd/{fd}")))
        real_fsync(fd)

    with patch.object(fragment_recovery.os, "fsync", side_effect=record_sync):
        first = fragment_recovery._save_journal("scope", "items", 1, [], [])
        second = fragment_recovery._save_journal("scope", "items", 2, [], [])
    assert synced.count(first) == 1
    assert synced.count(second) == 1


def test_journal_directory_and_parent_sync_on_creation_and_recreation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(fragment_recovery.settings, "cache_dir", tmp_path)
    directory = tmp_path / "embedding-fragment-recovery"
    with patch.object(fragment_recovery, "_sync_directory") as sync:
        first = fragment_recovery._save_journal("scope", "items", 1, [], [])
        second = fragment_recovery._save_journal("scope", "items", 2, [], [])
        assert [c.args[0] for c in sync.call_args_list] == [tmp_path, directory, directory]
        first.unlink()
        second.unlink()
        directory.rmdir()
        fragment_recovery._save_journal("scope", "items", 3, [], [])
        assert [c.args[0] for c in sync.call_args_list][-2:] == [tmp_path, directory]
