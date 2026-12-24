"""File discovery with nested .gitignore support."""

import logging
import os
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePath

import pathspec

from vector_core.settings import settings
from vector_core.utils.hashing import hash_content

logger = logging.getLogger(__name__)


@dataclass
class DiscoveredFile:
    """Information about a discovered file."""

    path: Path  # Absolute path
    relative_path: str  # Relative to root
    size: int  # Size in bytes
    mtime: float  # Modification time (seconds since epoch)
    content_hash: str | None = None  # Lazy computed


@dataclass
class FileMetadata:
    """Lightweight file metadata for fast change detection."""

    relative_path: str
    size: int
    mtime: float
    content_hash: str


def _load_ignore_spec(path: Path) -> pathspec.GitIgnoreSpec | None:
    """Parse a gitignore-syntax file into a spec, or None if absent/unreadable."""
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return pathspec.GitIgnoreSpec.from_lines(f.read().splitlines())
    except OSError:
        return None


def _load_gitignore(root: Path) -> pathspec.GitIgnoreSpec | None:
    """Load root-level .gitignore patterns (kept for backwards compatibility)."""
    return _load_ignore_spec(root / ".gitignore")


# Ignore specs from the root down, each with the prefix its directory adds to
# paths relative to the root ("" or "docs/api/")
_IgnoreSpecs = list[tuple[str, pathspec.GitIgnoreSpec]]


def _is_ignored(
    rel_path: str, specs: _IgnoreSpecs, exclude_spec: pathspec.GitIgnoreSpec | None
) -> bool:
    """Decide whether a file is excluded by the accumulated ignore specs.

    Matching happens at file level (preserving historical behavior): the programmatic
    ``exclude_spec`` wins outright, then the deepest matching ignore file decides
    (``!`` negations re-include the file), falling back to shallower files and finally
    ``.git/info/exclude``. Each spec is matched relative to its own base directory, so
    a directory pattern such as ``build/`` still matches files nested beneath it.
    """
    if exclude_spec is not None and exclude_spec.match_file(rel_path):
        return True
    # Deepest spec first: the most specific ignore file takes precedence.
    for prefix, spec in reversed(specs):
        result = spec.check_file(rel_path[len(prefix) :])
        if result.include is not None:
            # include=True -> matched an ignore pattern; include=False -> negation.
            return result.include
    return False


class FileDiscovery:
    """
    Discovers files in a directory respecting .gitignore.

    Features:
    - Gitignore-aware file walking
    - Extension filtering
    - Size filtering
    - Content hash computation
    """

    # Directories to always exclude
    ALWAYS_EXCLUDE: set[str] = {
        ".git", ".svn", ".hg", "node_modules", "__pycache__",
        ".venv", "venv", ".tox", ".pytest_cache", ".mypy_cache",
        "dist", "build", ".next", ".nuxt", "target", "coverage",
    }

    def __init__(
        self,
        extensions: set[str] | None = None,
        max_size_kb: int | None = None,
        respect_gitignore: bool = True,
        exclude_patterns: list[str] | None = None,
        ignore_filenames: str | Iterable[str] = (".gitignore",),
    ):
        """
        Initialize file discovery.

        Args:
            extensions: File extensions to include (e.g., {".py", ".md"}).
                       If None, includes all files.
            max_size_kb: Max file size in KB. Default from settings.
            respect_gitignore: Whether to honor ignore files. Default True. When
                True, ``ignore_filenames`` (at every directory level) and
                ``.git/info/exclude`` are honored; when False, none are read.
            exclude_patterns: Additional gitignore-style patterns to exclude.
            ignore_filenames: Name(s) of gitignore-syntax ignore files honored at every
                directory level. Accepts a single string or an iterable of names.
                Defaults to ``(".gitignore",)``; consumers may add their own, e.g.
                ``(".gitignore", ".myignore")``.
        """
        self.extensions = extensions
        self.max_size_bytes = (max_size_kb or settings.max_file_size_kb) * 1024
        self.respect_gitignore = respect_gitignore
        self.exclude_patterns = exclude_patterns
        if isinstance(ignore_filenames, str):
            ignore_filenames = (ignore_filenames,)
        self.ignore_filenames = tuple(ignore_filenames)

    def _ignore_specs(self, directory: Path, prefix: str) -> _IgnoreSpecs:
        """Ignore specs defined directly in ``directory`` (e.g. its own .gitignore)."""
        if not self.respect_gitignore:
            return []
        loaded = [_load_ignore_spec(directory / name) for name in self.ignore_filenames]
        return [(prefix, spec) for spec in loaded if spec is not None]

    def _root_ignore_specs(self, root: Path) -> _IgnoreSpecs:
        """Root-level specs: ``.git/info/exclude`` (lowest precedence), then ignore files.

        The user's global ``core.excludesFile`` is intentionally not consulted, so that
        discovery stays reproducible and independent of per-machine git configuration.
        """
        if not self.respect_gitignore:
            return []
        info_exclude = _load_ignore_spec(root / ".git" / "info" / "exclude")
        specs = [("", info_exclude)] if info_exclude is not None else []
        return specs + self._ignore_specs(root, "")

    def _walk(  # noqa: PLR0912
        self, root: Path
    ) -> Iterator[tuple[Path, str, os.stat_result]]:
        """Walk ``root`` yielding ``(abs_path, rel_path, stat)`` for indexable files.

        Shared by :meth:`discover` and :meth:`scan_metadata` so the two cannot drift
        apart. Directories are pruned only by name (always-excluded dirs, dot
        directories, symlinks); ignore files are matched at file level using specs
        accumulated from the root down to each file, with git's "deeper overrides
        shallower" precedence. Also handles hidden-file and symlink skipping,
        extension filtering, and size limits.

        The order is that of a top-down ``os.walk``: a directory's files, then its
        subdirectories. Not following symlinks prevents infinite loops.
        """
        exclude_spec = (
            pathspec.GitIgnoreSpec.from_lines(self.exclude_patterns)
            if self.exclude_patterns
            else None
        )
        # Directories to visit, each with its path prefix and its parent's specs
        pending: list[tuple[Path, str, _IgnoreSpecs]] = [(root, "", [])]
        while pending:
            directory, prefix, specs = pending.pop()
            try:
                with os.scandir(directory) as scan:
                    entries = list(scan)
            except OSError:
                continue
            if prefix:
                specs = specs + self._ignore_specs(directory, prefix)
            else:
                specs = self._root_ignore_specs(root)

            subdirectories: list[tuple[Path, str, _IgnoreSpecs]] = []
            for entry in entries:
                try:
                    if entry.name.startswith(".") or entry.is_symlink():
                        continue
                    if entry.is_dir():
                        # Ignore files are NOT used to prune directories: matching happens
                        # at file level, preserving historical behavior (a deeper
                        # "!dir/keep" can still re-include a file under an
                        # otherwise-ignored directory).
                        if entry.name not in self.ALWAYS_EXCLUDE:
                            path = Path(entry.path)
                            subdirectories.append((path, f"{prefix}{entry.name}/", specs))
                        continue
                    if (
                        self.extensions
                        and PurePath(entry.name).suffix.lower() not in self.extensions
                    ):
                        continue
                    rel_path = prefix + entry.name
                    if _is_ignored(rel_path, specs, exclude_spec):
                        continue
                    stat = entry.stat()
                except OSError:
                    continue
                if stat.st_size == 0 or stat.st_size > self.max_size_bytes:
                    continue
                yield Path(entry.path), rel_path, stat
            pending.extend(reversed(subdirectories))

    def discover(
        self,
        root: Path | str,
        include_content: bool = False,
    ) -> Iterator[DiscoveredFile]:
        """
        Discover files in a directory.

        Args:
            root: Root directory to scan
            include_content: Whether to read and hash file content

        Yields:
            DiscoveredFile for each discovered file
        """
        root = Path(root).resolve()
        for file_path, rel_path, stat in self._walk(root):
            # Compute content hash if requested
            content_hash = None
            if include_content:
                try:
                    content = file_path.read_text(encoding="utf-8", errors="ignore")
                    content_hash = hash_content(content)
                except OSError as e:
                    # File access error (permissions, deleted, etc.)
                    logger.debug(f"File access error for {rel_path}: {e}")
                    continue
                except UnicodeDecodeError as e:
                    # Encoding issue despite errors="ignore" (rare)
                    logger.debug(f"Encoding error for {rel_path}: {e}")
                    continue

            yield DiscoveredFile(
                path=file_path,
                relative_path=rel_path,
                size=stat.st_size,
                mtime=stat.st_mtime,
                content_hash=content_hash,
            )

    def scan_metadata(
        self,
        root: Path | str,
    ) -> Iterator[tuple[str, float, int]]:
        """
        Fast scan returning only (rel_path, mtime, size) for each file.

        This is much faster than discover() as it doesn't read file content.
        Use for quick change detection before committing to full file reads.

        Args:
            root: Root directory to scan

        Yields:
            Tuple of (relative_path, mtime, size_bytes)
        """
        root = Path(root).resolve()
        for _file_path, rel_path, stat in self._walk(root):
            yield (rel_path, stat.st_mtime, stat.st_size)


def get_file_hash(file_path: Path) -> str | None:
    """Get hash of file content without loading full content into memory."""
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        return hash_content(content)
    except OSError as e:
        # File access error (permissions, deleted, locked, etc.)
        logger.debug(f"File access error hashing {file_path}: {e}")
        return None
    except UnicodeDecodeError as e:
        # Encoding issue despite errors="ignore" (rare)
        logger.debug(f"Encoding error hashing {file_path}: {e}")
        return None


def read_file_content(file_path: Path) -> tuple[str, str, int] | None:
    """
    Read file and return (content, hash, line_count).

    Returns None if file cannot be read.
    """
    try:
        content = file_path.read_text(encoding="utf-8", errors="ignore")
        return (content, hash_content(content), content.count("\n") + 1)
    except OSError as e:
        # File access error (permissions, deleted, locked, etc.)
        logger.debug(f"File access error reading {file_path}: {e}")
        return None
    except UnicodeDecodeError as e:
        # Encoding issue despite errors="ignore" (rare)
        logger.debug(f"Encoding error reading {file_path}: {e}")
        return None
