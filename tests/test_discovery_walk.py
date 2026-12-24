import os
import random
from pathlib import Path
from unittest.mock import patch

import pathspec
import pytest

from vector_core.indexing.discovery import FileDiscovery
from vector_core.utils.hashing import hash_content

EXCLUDED = {
    ".git",
    ".svn",
    ".hg",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    ".tox",
    ".pytest_cache",
    ".mypy_cache",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "target",
    "coverage",
}


def reference(
    root: Path, extensions: set[str] | None, excludes: list[str]
) -> list[tuple[str, float, int, str]]:
    def load(path: Path) -> pathspec.GitIgnoreSpec | None:
        try:
            return pathspec.GitIgnoreSpec.from_lines(
                path.read_text(encoding="utf-8", errors="ignore").splitlines()
            )
        except OSError:
            return None

    extra = pathspec.GitIgnoreSpec.from_lines(excludes)
    by_dir: dict[Path, list[tuple[Path, pathspec.GitIgnoreSpec]]] = {}
    result = []
    for dirname, dirs, files in os.walk(root, followlinks=False):
        current = Path(dirname)
        specs = list(by_dir.get(current.parent, []))
        paths = (
            [root / ".git/info/exclude", root / ".gitignore"]
            if current == root
            else [current / ".gitignore"]
        )
        for path in paths:
            spec = load(path)
            if spec is not None:
                specs.append((current, spec))
        by_dir[current] = specs
        dirs[:] = [
            name
            for name in dirs
            if name not in EXCLUDED
            and not name.startswith(".")
            and not (current / name).is_symlink()
        ]
        for name in files:
            path = current / name
            rel = str(path.relative_to(root))
            if (
                name.startswith(".")
                or path.is_symlink()
                or (extensions and path.suffix.lower() not in extensions)
                or extra.match_file(rel)
            ):
                continue
            ignored = False
            for base, spec in reversed(specs):
                match = spec.check_file(str(path.relative_to(base))).include
                if match is not None:
                    ignored = match
                    break
            if ignored:
                continue
            try:
                stat = path.stat()
                if 0 < stat.st_size <= 1024:
                    result.append(
                        (
                            rel,
                            stat.st_mtime,
                            stat.st_size,
                            hash_content(path.read_text(encoding="utf-8", errors="ignore")),
                        )
                    )
            except OSError:
                continue
    return result


def test_random_trees_match_v114(tmp_path: Path) -> None:
    rng = random.Random(493)
    for seed in range(30):
        root = tmp_path / str(seed)
        root.mkdir()
        dirs = [
            root,
            *(
                root / name
                for name in ("dir", "dir/tmp", "other", ".hidden", "node_modules", "build")
            ),
        ]
        for directory in dirs:
            directory.mkdir(parents=True, exist_ok=True)
            for name in rng.sample(
                ["a.py", "b.txt", "keep.log", "drop.log", "é.py", ".secret", "empty", "large.py"], 5
            ):
                (directory / name).write_text(
                    ""
                    if name == "empty"
                    else "x" * (1025 if name == "large.py" else rng.randint(1, 8))
                )
            if rng.choice([True, False]):
                (directory / ".gitignore").write_text(
                    "\n".join(
                        rng.sample(
                            ["*.log", "/build", "dir/", "!keep.log", "**/tmp", "# comment", ""], 4
                        )
                    )
                )
        (root / ".git/info").mkdir(parents=True)
        (root / ".git/info/exclude").write_text("b.txt\n")
        (root / "link.py").symlink_to(root / "a.py")
        (root / "linkdir").symlink_to(root / "dir", target_is_directory=True)
        (root / "dangling").symlink_to(root / "missing")
        for extensions in (None, {".py", ".log"}):
            for excludes in ([], ["other/", "!other/keep.log"]):
                discovery = FileDiscovery(
                    extensions=extensions, exclude_patterns=excludes, max_size_kb=1
                )
                expected = reference(root, extensions, excludes)
                actual = list(discovery.discover(root, include_content=True))
                assert [
                    (f.relative_path, f.mtime, f.size, f.content_hash) for f in actual
                ] == expected
                assert list(discovery.scan_metadata(root)) == [row[:3] for row in expected]


def test_unreadable_directory_is_skipped(tmp_path: Path) -> None:
    if os.geteuid() == 0:
        pytest.skip("root can read mode 000 directories")
    folder = tmp_path / "private"
    folder.mkdir()
    (folder / "file").write_text("x")
    folder.chmod(0)
    try:
        assert list(FileDiscovery().discover(tmp_path)) == []
    finally:
        folder.chmod(0o700)


def test_file_removed_before_read_is_skipped(tmp_path: Path) -> None:
    path = tmp_path / "file"
    path.write_text("x")
    original = Path.read_text

    def remove_before_read(self: Path, *args: object, **kwargs: object) -> str:
        if self == path:
            self.unlink()
        return original(self, *args, **kwargs)

    with patch.object(Path, "read_text", remove_before_read):
        assert list(FileDiscovery().discover(tmp_path, include_content=True)) == []


def test_non_utf8_filename_matches_v114(tmp_path: Path) -> None:
    name = os.fsdecode(b"bad-\xff.py")
    (tmp_path / name).write_text("content")
    expected = reference(tmp_path, None, [])
    files = list(FileDiscovery(max_size_kb=1).discover(tmp_path, include_content=True))
    assert [(f.relative_path, f.mtime, f.size, f.content_hash) for f in files] == expected
    assert list(FileDiscovery(max_size_kb=1).scan_metadata(tmp_path)) == [
        row[:3] for row in expected
    ]
