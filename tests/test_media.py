"""Image normalization, the content-addressed media store and embedding source payloads."""

import hashlib
import inspect
import io
import os
import stat
import struct
import threading
import time
import zlib
from pathlib import Path

import pytest
from PIL import Image, ImageOps

from vector_core.embeddings.media import (
    EMBEDDING_SOURCE_KEY,
    ImagePart,
    MediaStore,
    MultimodalInput,
    NormalizedImage,
    TextPart,
    build_embedding_source,
    extract_media_shas,
    normalize_image,
    parse_embedding_source,
)
from vector_core.utils.locking import file_lock

SHA = "a" * 64


def encode(image: Image.Image, fmt: str = "PNG", **kwargs: object) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, fmt, **kwargs)
    return buffer.getvalue()


def decode(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data))


# --- normalize_image ---


def test_exif_orientation_is_applied():
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # Rotate 90 degrees clockwise to display.
    result = normalize_image(encode(image, "JPEG", exif=exif), fmt="png")
    assert (result.width, result.height) == (20, 40)
    assert decode(result.data).getexif().get(0x0112) is None


def test_alpha_is_flattened_onto_white():
    image = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    image.putpixel((0, 0), (0, 0, 255, 255))
    result = normalize_image(encode(image), fmt="png")
    pixels = decode(result.data)
    assert pixels.mode == "RGB"
    assert pixels.getpixel((3, 3)) == (255, 255, 255)
    assert pixels.getpixel((0, 0)) == (0, 0, 255)


def test_palette_transparency_is_flattened():
    image = Image.new("P", (2, 2), 0)
    image.putpalette([0, 0, 0, 10, 20, 30] + [0] * 762)
    image.putpixel((1, 1), 1)
    result = normalize_image(encode(image, transparency=0), fmt="png")
    pixels = decode(result.data)
    assert pixels.getpixel((0, 0)) == (255, 255, 255)
    assert pixels.getpixel((1, 1)) == (10, 20, 30)


@pytest.mark.parametrize("mode", ["I;16", "I"])
def test_16_bit_samples_are_scaled_not_clipped(mode):
    image = Image.new(mode, (3, 1))
    for x, value in enumerate((0, 32768, 65535)):
        image.putpixel((x, 0), value)
    pixels = decode(normalize_image(encode(image), fmt="png").data)
    assert [pixels.getpixel((x, 0)) for x in range(3)] == [
        (0, 0, 0),
        (128, 128, 128),
        (255, 255, 255),
    ]


@pytest.mark.parametrize("mode", ["RGBa", "La"])
def test_premultiplied_alpha_is_flattened_onto_white(monkeypatch, mode):
    # Few encoders write premultiplied images, so substitute one after decoding.
    transparent = Image.new(mode, (2, 2), (0,) * len(mode))
    monkeypatch.setattr(ImageOps, "exif_transpose", lambda image: transparent)
    pixels = decode(normalize_image(encode(Image.new("RGB", (2, 2))), fmt="png").data)
    assert pixels.getpixel((0, 0)) == (255, 255, 255)


def test_default_source_limit_is_below_the_pillow_warning():
    default = inspect.signature(normalize_image).parameters["max_source_pixels"].default
    assert default < Image.MAX_IMAGE_PIXELS


@pytest.mark.parametrize(
    ("size", "max_pixels", "max_dimension"),
    [((2000, 1000), 500_000, 4096), ((5000, 10), 10**9, 4096), ((1, 10**5), 1000, 4096)],
)
def test_downscale_preserves_aspect_within_bounds(size, max_pixels, max_dimension):
    source = Image.new("RGB", size, (1, 2, 3))
    result = normalize_image(
        encode(source), max_pixels=max_pixels, max_dimension=max_dimension, fmt="png"
    )
    assert result.width >= 1 and result.height >= 1
    assert result.width * result.height <= max_pixels
    assert max(result.width, result.height) <= max_dimension
    # Aspect is preserved up to whole-pixel rounding, unless a side is clamped to one pixel.
    if min(result.width, result.height) > 1:
        assert abs(result.height - result.width * size[1] / size[0]) <= 1
    assert decode(result.data).size == (result.width, result.height)


def test_small_images_keep_their_size():
    result = normalize_image(encode(Image.new("RGB", (30, 20))))
    assert (result.width, result.height, result.mime) == (30, 20, "image/jpeg")


def test_source_pixel_limit_rejects_bombs():
    data = encode(Image.new("L", (2000, 2000)))
    with pytest.raises(ValueError, match="source limit"):
        normalize_image(data, max_source_pixels=1_000_000)


def test_pillow_bomb_error_becomes_value_error(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    with pytest.raises(ValueError, match="decompression bomb"):
        normalize_image(encode(Image.new("L", (50, 50))))


def test_corrupt_image_is_rejected():
    with pytest.raises(ValueError, match="Cannot decode"):
        normalize_image(b"not an image")


@pytest.mark.parametrize(("fmt", "mime"), [("jpeg", "image/jpeg"), ("png", "image/png")])
def test_output_is_deterministic(tmp_path: Path, fmt, mime):
    path = tmp_path / "image.png"
    path.write_bytes(encode(Image.new("RGB", (64, 48), (10, 200, 30))))
    first, second = (normalize_image(path, fmt=fmt) for _ in range(2))
    assert first == second
    assert first.mime == mime
    assert first.sha256 == hashlib.sha256(first.data).hexdigest()
    assert decode(first.data).format == fmt.upper()


def test_invalid_options_are_rejected():
    data = encode(Image.new("RGB", (2, 2)))
    for kwargs in ({"max_pixels": 0}, {"jpeg_quality": 101}, {"fmt": "gif"}):
        with pytest.raises(ValueError):
            normalize_image(data, **kwargs)


# --- MediaStore ---


def test_store_writes_content_addressed_private_files(tmp_path: Path):
    store = MediaStore(tmp_path / "media")
    sha = store.put(b"blob")
    path = store.path_for(sha)
    assert sha == hashlib.sha256(b"blob").hexdigest()
    assert path == tmp_path / "media" / sha[:2] / sha
    assert store.read_bytes(sha) == b"blob" and store.exists(sha)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
    assert store.put(b"blob") == sha
    assert [entry.name for entry in path.parent.iterdir()] == [sha]  # No temporary files.


def test_store_default_root_is_shared_data(monkeypatch, tmp_path: Path):
    from vector_core.settings import settings  # noqa: PLC0415

    monkeypatch.setattr(settings, "shared_data_dir", tmp_path)
    assert MediaStore().root == tmp_path / "media"


def test_failed_write_leaves_no_blob(tmp_path: Path, monkeypatch):
    store = MediaStore(tmp_path)

    def fail(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        store.put(b"blob")
    assert store.list_blobs() == []
    assert not any(
        path.is_file() and ".locks" not in path.relative_to(tmp_path).parts
        for path in tmp_path.rglob("*")
    )


@pytest.mark.parametrize("bad", ["../" + "a" * 61, "A" * 64, "a" * 63, "/etc/passwd", 5])
def test_store_rejects_non_digests(tmp_path: Path, bad):
    with pytest.raises(ValueError):
        MediaStore(tmp_path).path_for(bad)


def test_put_normalized(tmp_path: Path):
    image = normalize_image(encode(Image.new("RGB", (8, 6))))
    part = MediaStore(tmp_path).put_normalized(image)
    assert part == ImagePart(image.sha256, "image/jpeg", 8, 6)


def test_put_normalized_checks_the_digest_before_writing(tmp_path: Path):
    store = MediaStore(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        store.put_normalized(NormalizedImage(b"bytes", SHA, "image/png", 1, 1))
    assert store.list_blobs() == []


def test_put_rewrites_a_blob_collected_meanwhile(tmp_path: Path, monkeypatch):
    store = MediaStore(tmp_path)
    sha = store.put(b"blob")

    def collected(path: object) -> None:
        store.path_for(sha).unlink()
        raise FileNotFoundError(path)

    monkeypatch.setattr(os, "utime", collected)
    assert store.put(b"blob") == sha
    assert store.read_bytes(sha) == b"blob"


def test_store_ignores_and_replaces_symlinks(tmp_path: Path):
    store = MediaStore(tmp_path / "media")
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "secret"
    secret.write_bytes(b"secret")
    sha = hashlib.sha256(b"blob").hexdigest()
    linked = "cd" + "0" * 62
    (outside / linked).write_bytes(b"elsewhere")
    store.root.mkdir()
    (store.root / "cd").symlink_to(outside)  # A symlinked shard.
    shard = store.root / sha[:2]
    shard.mkdir()
    store.path_for(sha).symlink_to(secret)  # A symlinked blob.
    (shard / (sha[:2] + "1" * 62)).mkdir()  # A directory named like a blob.
    assert store.list_blobs() == []
    assert store.gc(set(), min_age_days=0, dry_run=False).deleted == []
    assert store.put(b"blob") == sha
    assert not store.path_for(sha).is_symlink()
    assert store.read_bytes(sha) == b"blob" and secret.read_bytes() == b"secret"
    assert (outside / linked).exists()


def test_gc_rechecks_age_before_deleting(tmp_path: Path):
    class Stale(MediaStore):
        """Lists old blobs, then another process refreshes one and deletes another."""

        def list_blobs(self) -> list[tuple[str, Path, int, float]]:
            blobs = super().list_blobs()
            self.path_for(gone).unlink()
            return [(sha, path, size, 0.0) for sha, path, size, _ in blobs]

    store = Stale(tmp_path)
    fresh = store.put(b"stored again since listing")
    gone = store.put(b"collected by another process")
    result = store.gc(set(), min_age_days=7, dry_run=False)
    assert result.deleted == [] and result.kept_recent == 1
    assert store.exists(fresh)


def test_gc_removes_emptied_shards(tmp_path: Path):
    store = MediaStore(tmp_path)
    sha = store.put(b"blob")
    store.gc(set(), min_age_days=0, dry_run=False, now=10**12)
    assert not store.path_for(sha).parent.exists()
    assert store.put(b"blob") == sha


@pytest.mark.parametrize("days", [float("nan"), float("inf"), -1.0])
def test_gc_rejects_invalid_ages(tmp_path: Path, days):
    with pytest.raises(ValueError, match="finite"):
        MediaStore(tmp_path).gc(set(), min_age_days=days)


def test_gc_age_window_and_dry_run(tmp_path: Path):
    store = MediaStore(tmp_path)
    kept, old, recent = (store.put(data) for data in (b"kept", b"old", b"recent"))
    now = 10_000_000.0
    for sha, age_days in ((kept, 30), (old, 30), (recent, 1)):
        os.utime(store.path_for(sha), (now - age_days * 86400,) * 2)
    (tmp_path / "ab").mkdir()
    (tmp_path / "ab" / "foreign").write_bytes(b"x")

    dry = store.gc({kept}, min_age_days=7, now=now)
    assert (dry.deleted, dry.kept_recent, dry.total_blobs, dry.dry_run) == ([old], 1, 3, True)
    assert dry.freed_bytes == 3 and store.exists(old)

    applied = store.gc({kept}, min_age_days=7, dry_run=False, now=now)
    assert applied.deleted == [old] and not store.exists(old)
    assert store.exists(kept) and store.exists(recent)
    assert (tmp_path / "ab" / "foreign").exists()


def test_put_refreshes_gc_grace_period(tmp_path: Path):
    store = MediaStore(tmp_path)
    sha = store.put(b"blob")
    os.utime(store.path_for(sha), (0, 0))
    store.put(b"blob")
    assert store.gc(set(), min_age_days=7).deleted == []


# --- Embedding sources ---

ITEM = MultimodalInput((TextPart("caption"), ImagePart(SHA, "image/png", 4, 3)))


def test_source_round_trip():
    source = build_embedding_source(ITEM, prep={"fmt": "png"})
    assert source == {
        "schema": 1,
        "parts": [
            {"type": "text", "text": "caption"},
            {"type": "image", "sha256": SHA, "mime": "image/png", "width": 4, "height": 3},
        ],
        "prep": {"fmt": "png"},
    }
    assert parse_embedding_source({EMBEDDING_SOURCE_KEY: source}) == ITEM
    assert parse_embedding_source({"content": "text"}) is None
    assert ITEM.modalities == frozenset({"text", "image"})
    assert ITEM.media_shas == {SHA}


@pytest.mark.parametrize(
    "source",
    [
        {"schema": 2, "parts": [{"type": "text", "text": "x"}]},
        {"schema": True, "parts": [{"type": "text", "text": "x"}]},
        {"schema": 1, "parts": []},
        {"schema": 1, "parts": [{"type": "audio", "sha256": SHA}]},
        {"schema": 1, "parts": [{"type": "text", "text": "x", "extra": 1}]},
        {"schema": 1, "parts": [{"type": "image", "sha256": "../x", "mime": "image/png"}]},
        {"schema": 1, "parts": [{"type": "image", "sha256": SHA, "mime": "text/html"}]},
        {"schema": 1, "parts": [{"type": "text", "text": "x"}], "future": True},
        "not an object",
    ],
)
def test_malformed_sources_fail_closed(source):
    with pytest.raises(ValueError):
        parse_embedding_source({EMBEDDING_SOURCE_KEY: source})


def test_inputs_validate_parts():
    with pytest.raises(ValueError):
        MultimodalInput(())
    with pytest.raises(ValueError):
        ImagePart(SHA, "image/png", width=0)


def test_extract_media_shas_survives_unknown_schemas():
    other = "b" * 64
    payload = {
        EMBEDDING_SOURCE_KEY: {"schema": 9, "items": [{"blob": SHA}, {"nested": [other]}]},
        "elsewhere": "c" * 64,
    }
    assert extract_media_shas(payload) == {SHA, other}
    assert extract_media_shas({}) == set()


def test_normalize_16bit_grayscale_preserves_transparency_key_onto_white():
    def _chunk(tag: bytes, payload: bytes) -> bytes:
        return (
            struct.pack(">I", len(payload))
            + tag
            + payload
            + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 2, 1, 16, 0, 0, 0, 0)
    trns = struct.pack(">H", 0)
    raw_scanline = b"\x00" + struct.pack(">HH", 0, 32768)
    png16 = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"tRNS", trns)
        + _chunk(b"IDAT", zlib.compress(raw_scanline))
        + _chunk(b"IEND", b"")
    )

    normalized = normalize_image(png16, fmt="png")
    with Image.open(io.BytesIO(normalized.data)) as out:
        assert out.mode == "RGB"
        assert out.getpixel((0, 0)) == (255, 255, 255)
        assert out.getpixel((1, 0)) == (128, 128, 128)


def test_gc_and_put_serialize_on_shard_lock(tmp_path):
    store = MediaStore(tmp_path)
    blob = b"concurrent-refresh-blob"
    sha = store.put(blob)
    path = store.path_for(sha)
    old = time.time() - 10 * 86400
    os.utime(path, (old, old))

    # Hold the shard lock so gc() blocks before its critical section while the
    # blob is refreshed; once unlocked, gc() must observe the fresh mtime.
    gc_result: list[object] = []
    with file_lock(store._shard_lock_path(sha[:2])):
        worker = threading.Thread(
            target=lambda: gc_result.append(store.gc(set(), min_age_days=7, dry_run=False))
        )
        worker.start()
        time.sleep(0.05)
        assert worker.is_alive()
        os.utime(path)
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert len(gc_result) == 1
    assert gc_result[0].deleted == []  # type: ignore[attr-defined]
    assert gc_result[0].kept_recent == 1  # type: ignore[attr-defined]
    assert store.exists(sha)
    assert store.read_bytes(sha) == blob
