"""Regression tests for lock pathname inode stability."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

from vector_core.utils import locking


def test_sync_waiter_cannot_overlap_new_arrival(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "resource"
    waiter_opened = threading.Event()
    allow_waiter = threading.Event()
    waiter_entered = threading.Event()
    real_open = locking.os.open

    def controlled_open(path: str, flags: int, *args: int) -> int:
        fd = real_open(path, flags, *args)
        if threading.current_thread().name == "inode-waiter":
            waiter_opened.set()
            allow_waiter.wait()
        return fd

    monkeypatch.setattr(locking.os, "open", controlled_open)

    def wait_on_old_inode() -> None:
        with locking.file_lock(target, timeout=10.0):
            waiter_entered.set()

    waiter = threading.Thread(target=wait_on_old_inode, name="inode-waiter")
    try:
        with locking.file_lock(target):
            waiter.start()
            assert waiter_opened.wait(10)
        with locking.file_lock(target):
            allow_waiter.set()
            assert not waiter_entered.wait(0.15)
    finally:
        # An assertion during setup must not leave a blocked open in the
        # process. Every subsequent fork waits for all such opens to finish.
        allow_waiter.set()
        if waiter.ident is not None:
            waiter.join(timeout=10)

    assert not waiter.is_alive()
    assert waiter_entered.is_set()
    assert target.with_suffix(".lock").exists()


async def test_async_waiter_cannot_overlap_new_arrival(monkeypatch, tmp_path: Path) -> None:
    lock_dir = tmp_path / "locks"
    waiter_opened = threading.Event()
    allow_waiter = threading.Event()
    waiter_entered = asyncio.Event()
    open_count = 0
    count_lock = threading.Lock()
    real_open = locking.os.open

    def controlled_open(path: str, flags: int, *args: int) -> int:
        nonlocal open_count
        fd = real_open(path, flags, *args)
        with count_lock:
            open_count += 1
            current = open_count
        if current == 2:
            waiter_opened.set()
            allow_waiter.wait()
        return fd

    monkeypatch.setattr(locking.os, "open", controlled_open)

    async def wait_on_old_inode() -> None:
        async with locking.async_file_lock("resource", timeout=10.0, lock_dir=lock_dir):
            waiter_entered.set()

    waiter = None
    try:
        async with locking.async_file_lock("resource", lock_dir=lock_dir):
            waiter = asyncio.create_task(wait_on_old_inode())
            assert await asyncio.to_thread(waiter_opened.wait, 10)
        async with locking.async_file_lock("resource", lock_dir=lock_dir):
            allow_waiter.set()
            await asyncio.sleep(0.15)
            assert not waiter_entered.is_set()
    finally:
        allow_waiter.set()
        if waiter is not None:
            await waiter

    assert waiter_entered.is_set()
    assert (lock_dir / "resource.lock").exists()
