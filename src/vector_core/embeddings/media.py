"""Multimodal embedding inputs, image normalization and a content-addressed media store."""

import hashlib
import io
import math
import os
import re
import stat
import tempfile
import time
from array import array
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Literal

from vector_core.utils.locking import file_lock

EMBEDDING_SOURCE_KEY = "embedding_source"
EMBEDDING_DORMANT_KEY = "embedding_dormant"
IMAGE_MIME_TYPES = frozenset({"image/jpeg", "image/png", "image/webp", "image/gif", "image/bmp"})
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SOURCE_SCHEMA = 1
_ALPHA_MODES = frozenset({"RGBA", "RGBa", "LA", "La", "PA"})
_INTEGER_MODES = frozenset({"I", "I;16", "I;16B", "I;16L", "I;16N"})


def _check_sha256(value: object) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("Media digest must be 64 lowercase hexadecimal characters")
    return value


@dataclass(frozen=True)
class TextPart:
    text: str
    type: ClassVar[str] = "text"

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError("Text part must hold a string")


@dataclass(frozen=True)
class ImagePart:
    """An image held in a MediaStore (or supplied inline) under its SHA-256 digest."""

    sha256: str
    mime: str
    width: int | None = None
    height: int | None = None
    type: ClassVar[str] = "image"

    def __post_init__(self) -> None:
        _check_sha256(self.sha256)
        if self.mime not in IMAGE_MIME_TYPES:
            raise ValueError(f"Unsupported image MIME type {self.mime!r}")
        for size in (self.width, self.height):
            if size is not None and (type(size) is not int or size <= 0):
                raise ValueError("Image dimensions must be positive integers")


@dataclass(frozen=True)
class MultimodalInput:
    """One embedding input made of ordered text and image parts."""

    parts: tuple[TextPart | ImagePart, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "parts", tuple(self.parts))
        if not self.parts:
            raise ValueError("Multimodal input needs at least one part")
        if not all(isinstance(part, (TextPart, ImagePart)) for part in self.parts):
            raise ValueError("Multimodal input parts must be TextPart or ImagePart")

    @property
    def modalities(self) -> frozenset[str]:
        return frozenset(part.type for part in self.parts)

    @property
    def media_shas(self) -> set[str]:
        return {part.sha256 for part in self.parts if isinstance(part, ImagePart)}


def accepts_multimodal(
    supported_modalities: Collection[str], input_encoding: str, modalities: Collection[str]
) -> bool:
    """Whether a model can embed a multimodal input with these modalities.

    Multimodal requests carry structured content, so they need a model with a
    modality beyond text that takes text input, even for text-only parts.
    """
    return (
        input_encoding == "text"
        and bool(set(supported_modalities) - {"text"})
        and set(modalities) <= set(supported_modalities)
    )


@dataclass(frozen=True)
class NormalizedImage:
    data: bytes
    sha256: str
    mime: str
    width: int
    height: int


@dataclass(frozen=True)
class MediaStoreGCResult:
    referenced: int
    total_blobs: int
    deleted: list[str]
    kept_recent: int
    freed_bytes: int
    dry_run: bool


def _pillow() -> tuple[Any, Any]:
    try:
        from PIL import Image, ImageOps  # noqa: PLC0415 - optional dependency
    except ImportError as error:
        raise ImportError(
            "Image normalization requires Pillow: pip install vector-core[media]"
        ) from error
    return Image, ImageOps


def _fit(width: int, height: int, max_pixels: int, max_dimension: int) -> tuple[int, int]:
    """Largest aspect-preserving size within both bounds, never below 1x1."""
    scale = min(1.0, math.sqrt(max_pixels / (width * height)), max_dimension / max(width, height))
    if scale >= 1.0:
        return width, height
    new_width = min(max_dimension, max(1, math.floor(width * scale)))
    new_height = min(max_dimension, max(1, math.floor(height * scale)))
    # Clamping a sliver to one pixel, or float rounding, can still overshoot the pixel budget.
    if new_width * new_height > max_pixels:
        if new_width >= new_height:
            new_width = max(1, max_pixels // new_height)
        else:
            new_height = max(1, max_pixels // new_width)
    return new_width, new_height


def normalize_image(
    source: bytes | Path,
    *,
    max_pixels: int = 1_003_520,
    max_dimension: int = 4096,
    fmt: Literal["jpeg", "png"] = "jpeg",
    jpeg_quality: int = 90,
    max_source_pixels: int = 89_000_000,
) -> NormalizedImage:
    """Decode, orient, flatten onto white, bound and re-encode an image deterministically.

    The default source limit stays below Pillow's decompression bomb warning
    (about 89.5 million pixels). Pillow refuses images over twice that
    whatever ``max_source_pixels`` allows.
    """
    if min(max_pixels, max_dimension, max_source_pixels) <= 0:
        raise ValueError("Image size limits must be positive")
    if fmt not in {"jpeg", "png"}:
        raise ValueError(f"Unsupported normalized image format {fmt!r}")
    if not 1 <= jpeg_quality <= 100:
        raise ValueError("JPEG quality must be between 1 and 100")
    image_module, image_ops = _pillow()
    data = source.read_bytes() if isinstance(source, Path) else source
    try:
        with image_module.open(io.BytesIO(data)) as opened:
            # Opening reads only the header, so this rejects bombs before decoding pixels.
            if opened.width * opened.height > max_source_pixels:
                raise ValueError(
                    f"Image has {opened.width * opened.height} pixels, "
                    f"more than the {max_source_pixels}-pixel source limit"
                )
            opened.load()
            image = image_ops.exif_transpose(opened)
    except image_module.DecompressionBombError as error:
        raise ValueError(f"Image rejected as a decompression bomb: {error}") from error
    except (OSError, SyntaxError) as error:
        raise ValueError(f"Cannot decode image: {error}") from error
    image = _to_rgb(image, image_module)
    size = _fit(image.width, image.height, max_pixels, max_dimension)
    if size != image.size:
        image = image.resize(size, image_module.Resampling.LANCZOS)
    image.info = {}  # Encode pixels only: no EXIF, ICC profile or comments.
    buffer = io.BytesIO()
    if fmt == "jpeg":
        image.save(buffer, "JPEG", quality=jpeg_quality, optimize=True)
    else:
        image.save(buffer, "PNG")
    encoded = buffer.getvalue()
    return NormalizedImage(
        data=encoded,
        sha256=hashlib.sha256(encoded).hexdigest(),
        mime=f"image/{fmt}",
        width=image.width,
        height=image.height,
    )


def _to_rgb(image: Any, image_module: Any) -> Any:
    """Convert a decoded Pillow image to opaque RGB flattened onto white."""
    transparency_mask: Any = None
    if image.mode in _INTEGER_MODES:
        raw = image.convert("I")
        transparent_sample = image.info.get("transparency")
        if isinstance(transparent_sample, int) and not isinstance(transparent_sample, bool):
            samples = array("i")
            samples.frombytes(raw.tobytes())
            transparency_mask = image_module.frombytes(
                "L",
                raw.size,
                bytes(0 if sample == transparent_sample else 255 for sample in samples),
            )
        # Scale 16-bit samples to 8 bits; converting directly clips them to white.
        image = raw.point(lambda value: value * (1 / 256)).convert("L")
        image.info = {}
    if transparency_mask is not None:
        flattened = image_module.new("RGB", image.size, (255, 255, 255))
        flattened.paste(image.convert("RGB"), mask=transparency_mask)
        return flattened
    if image.mode in _ALPHA_MODES or "transparency" in image.info:
        # Pillow converts premultiplied La only to LA.
        rgba = (image.convert("LA") if image.mode == "La" else image).convert("RGBA")
        flattened = image_module.new("RGB", rgba.size, (255, 255, 255))
        flattened.paste(rgba, mask=rgba.getchannel("A"))
        return flattened
    return image if image.mode == "RGB" else image.convert("RGB")


class MediaStore:
    """Content-addressed blobs at ``root/<sha[:2]>/<sha>``, written atomically.

    The default root is persistent shared data, not the reconstructible cache:
    stored points reference these blobs to re-embed after a model swap.
    """

    def __init__(self, root: Path | None = None):
        if root is None:
            from vector_core.settings import settings  # noqa: PLC0415

            root = settings.shared_data_dir / "media"
        self.root = Path(root).expanduser()

    def path_for(self, sha256: str) -> Path:
        _check_sha256(sha256)
        return self.root / sha256[:2] / sha256

    def exists(self, sha256: str) -> bool:
        return self.path_for(sha256).is_file()

    def read_bytes(self, sha256: str) -> bytes:
        return self.path_for(sha256).read_bytes()

    def _shard_lock_path(self, shard: str) -> Path:
        for directory in (self.root, self.root / ".locks"):
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(directory, 0o700)
        return self.root / ".locks" / shard

    def put(self, data: bytes) -> str:
        sha256 = hashlib.sha256(data).hexdigest()
        path = self.path_for(sha256)
        with file_lock(self._shard_lock_path(sha256[:2])):
            if not path.is_symlink() and path.is_file():
                try:
                    os.utime(path)  # Restart the garbage collection grace period.
                    return sha256
                except FileNotFoundError:
                    pass
            for directory in (self.root, path.parent):
                directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                os.chmod(directory, 0o700)
            fd, temp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-")
            try:
                with os.fdopen(fd, "wb") as handle:
                    handle.write(data)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(temp, 0o600)
                os.replace(temp, path)
            except BaseException:
                Path(temp).unlink(missing_ok=True)
                raise
        return sha256

    def put_normalized(self, image: NormalizedImage) -> ImagePart:
        if hashlib.sha256(image.data).hexdigest() != image.sha256:
            raise ValueError("Normalized image digest does not match its bytes")
        self.put(image.data)
        return ImagePart(image.sha256, image.mime, image.width, image.height)

    def list_blobs(self) -> list[tuple[str, Path, int, float]]:
        """Every stored blob as ``(sha256, path, size, mtime)``.

        Foreign files, directories and symlinks, including symlinked shards, are ignored.
        """
        blobs: list[tuple[str, Path, int, float]] = []
        if not self.root.is_dir():
            return blobs
        for shard in sorted(self.root.iterdir()):
            if (
                re.fullmatch(r"[0-9a-f]{2}", shard.name) is None
                or shard.is_symlink()
                or not shard.is_dir()
            ):
                continue
            try:
                paths = sorted(shard.iterdir())
            except FileNotFoundError:
                continue
            for path in paths:
                if not (_SHA256.fullmatch(path.name) and path.name[:2] == shard.name):
                    continue
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if stat.S_ISREG(info.st_mode):
                    blobs.append((path.name, path, info.st_size, info.st_mtime))
        return blobs

    def gc(
        self,
        referenced: set[str],
        *,
        min_age_days: float = 7.0,
        dry_run: bool = True,
        now: float | None = None,
    ) -> MediaStoreGCResult:
        """Delete unreferenced blobs older than ``min_age_days``; ``dry_run`` only reports.

        The age window protects blobs stored by writers whose points are not yet visible.
        """
        if not math.isfinite(min_age_days) or min_age_days < 0:
            raise ValueError("min_age_days must be a non-negative finite number")
        cutoff = (time.time() if now is None else now) - min_age_days * 86400
        blobs = self.list_blobs()
        deleted: list[str] = []
        kept_recent = freed = 0
        for sha256, path, size, mtime in blobs:
            if sha256 in referenced:
                continue
            if mtime > cutoff:
                kept_recent += 1
                continue
            if not dry_run:
                with file_lock(self._shard_lock_path(sha256[:2])):
                    try:
                        # Serialized with put(): re-check age under the shard lock before deleting.
                        if path.lstat().st_mtime > cutoff:
                            kept_recent += 1
                            continue
                        path.unlink()
                    except FileNotFoundError:
                        continue
                    try:
                        path.parent.rmdir()  # Only succeeds once the shard is empty.
                    except OSError:
                        pass
            deleted.append(sha256)
            freed += size
        return MediaStoreGCResult(
            referenced=len(referenced),
            total_blobs=len(blobs),
            deleted=deleted,
            kept_recent=kept_recent,
            freed_bytes=freed,
            dry_run=dry_run,
        )


def _part_dict(part: TextPart | ImagePart) -> dict[str, Any]:
    if isinstance(part, TextPart):
        return {"type": "text", "text": part.text}
    value: dict[str, Any] = {"type": "image", "sha256": part.sha256, "mime": part.mime}
    if part.width is not None:
        value["width"] = part.width
    if part.height is not None:
        value["height"] = part.height
    return value


def build_embedding_source(
    item: MultimodalInput, *, prep: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The payload value that lets a migration re-embed this input in another model."""
    source: dict[str, Any] = {
        "schema": _SOURCE_SCHEMA,
        "parts": [_part_dict(part) for part in item.parts],
    }
    if prep is not None:
        source["prep"] = prep
    return source


def _parse_part(value: object) -> TextPart | ImagePart:
    if not isinstance(value, dict):
        raise ValueError("Embedding source part must be an object")
    kind = value.get("type")
    if kind == "text" and value.keys() == {"type", "text"}:
        return TextPart(value["text"])
    if kind == "image" and {"type", "sha256", "mime"} <= value.keys() <= {
        "type",
        "sha256",
        "mime",
        "width",
        "height",
    }:
        return ImagePart(value["sha256"], value["mime"], value.get("width"), value.get("height"))
    raise ValueError(f"Malformed embedding source part of type {kind!r}")


def parse_embedding_source(payload: dict[str, Any]) -> MultimodalInput | None:
    """Read a payload's multimodal source; None when it has none. Fails closed."""
    if EMBEDDING_SOURCE_KEY not in payload:
        return None
    source = payload[EMBEDDING_SOURCE_KEY]
    if not isinstance(source, dict):
        raise ValueError("Embedding source must be an object")
    schema = source.get("schema")
    if type(schema) is not int or schema != _SOURCE_SCHEMA:
        raise ValueError(f"Unknown embedding source schema {schema!r}; upgrade vector-core")
    if unknown := sorted(source.keys() - {"schema", "parts", "prep"}):
        raise ValueError(f"Unknown embedding source keys: {', '.join(unknown)}")
    parts = source.get("parts")
    if not isinstance(parts, list) or not parts:
        raise ValueError("Embedding source needs a non-empty parts list")
    if "prep" in source and not isinstance(source["prep"], dict):
        raise ValueError("Embedding source preprocessing must be an object")
    return MultimodalInput(tuple(_parse_part(part) for part in parts))


def extract_media_shas(payload: dict[str, Any]) -> set[str]:
    """Every media digest a payload's source references.

    Scans the raw structure rather than parsing it, so a source from a newer
    schema still protects its blobs from garbage collection.
    """
    found: set[str] = set()
    pending: list[object] = [payload.get(EMBEDDING_SOURCE_KEY)]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str) and _SHA256.fullmatch(value):
            found.add(value)
    return found
