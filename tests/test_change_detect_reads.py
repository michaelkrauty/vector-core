import os
import random
from pathlib import Path
from unittest.mock import patch

import pytest

from vector_core.indexing.change_detect import ChangeDetector
from vector_core.indexing.discovery import FileDiscovery


def snapshot(root: Path) -> tuple[dict, dict]:
    files = list(FileDiscovery().discover(root, include_content=True))
    return (
        {
            f.relative_path: {"mtime": f.mtime, "size": f.size, "content_hash": f.content_hash}
            for f in files
        },
        {f.relative_path: f.content_hash for f in files},
    )


@pytest.mark.parametrize("change", ["none", "edit", "touch"])
def test_fast_reads_only_candidates(tmp_path: Path, change: str) -> None:
    for name in ("stable", "candidate"):
        (tmp_path / name).write_text("original")
    metadata, _ = snapshot(tmp_path)
    path = tmp_path / "candidate"
    if change == "edit":
        path.write_text("changed content")
    elif change == "touch":
        os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10))
    original = Path.read_text
    reads = []

    def record(self: Path, *args: object, **kwargs: object) -> str:
        reads.append(self.name)
        return original(self, *args, **kwargs)

    with patch.object(Path, "read_text", record):
        result = ChangeDetector().detect_changes_fast(tmp_path, metadata)
    assert reads == ([] if change == "none" else ["candidate"])
    assert [f.relative_path for f in result.modified] == (["candidate"] if change == "edit" else [])
    assert not result.added and not result.deleted


@pytest.mark.parametrize("change", ["edited", "too large", "empty", "symlink", "deleted"])
def test_file_that_changes_during_the_scan(tmp_path: Path, change: str) -> None:
    path = tmp_path / "note"
    path.write_text("original")
    detector = ChangeDetector(FileDiscovery(max_size_kb=1))
    scan = detector.discovery.scan_metadata

    def scan_before_a_change(root: Path) -> list[tuple[str, float, int]]:
        found = list(scan(root))
        path.unlink()
        if change == "symlink":
            path.symlink_to(tmp_path / ".hidden")
            path.readlink().write_text("elsewhere")
        elif change != "deleted":
            path.write_text({"edited": "edited meanwhile", "empty": ""}.get(change, "x" * 2000))
        return found

    with patch.object(detector.discovery, "scan_metadata", scan_before_a_change):
        added = detector.detect_changes_fast(tmp_path, {}).added
    assert added == list(detector.discovery.discover(tmp_path, include_content=True))
    assert len(added) == (change == "edited")


def test_random_edits_match_hash_detection(tmp_path: Path) -> None:
    rng = random.Random(842)
    for iteration in range(30):
        root = tmp_path / str(iteration)
        root.mkdir()
        for i in range(12):
            (root / str(i)).write_text("original")
        metadata, hashes = snapshot(root)
        names = list(map(str, range(12)))
        rng.shuffle(names)
        for operation, name in zip(
            ("touch", "edit", "grow", "delete", "rename"), names, strict=False
        ):
            path = root / name
            if operation == "touch":
                os.utime(path, (path.stat().st_atime, path.stat().st_mtime + 10))
            elif operation == "edit":
                path.write_text("modified")
                os.utime(path, (path.stat().st_atime, metadata[name]["mtime"] + 10))
            elif operation == "grow":
                path.write_text("longer content")
            elif operation == "delete":
                path.unlink()
            else:
                path.rename(root / "renamed")
        (root / "added").write_text("new")
        detector = ChangeDetector()
        assert detector.detect_changes_fast(root, metadata) == detector.detect_changes(root, hashes)
