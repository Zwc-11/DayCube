"""Who writes in a recording's folder, so that a deletion and a job do not meet in it.

A job that writes into a moment (its track, replay, backdrop, training or painting) does so inside ``working``. A deletion (``forget``) has the
folders ``cleared`` first: a job in one is told to stop and waited for, and none begins there until the deletion is over, nor after it, as the
recording is gone. This is known in one process: the API's, which runs these jobs and serves the deletions. What another program holds open
is ``forget``'s to wait for.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Callable, Collection, Iterator
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .vault import Vault

R = TypeVar("R")
MARK = "deleted.json"  # in a folder that a deletion has begun on (``forget``)
DELETED = "The recording was deleted"  # what a job in one says (``api.jobs``)
STOP_S = 30.0  # how long a deletion waits for the jobs it told to stop: they ask between two windows of a track, or each second. Chosen
_change = threading.Condition()
_working: Counter[Path] = Counter()
_clearing: Counter[Path] = Counter()


class Deleted(RuntimeError):
    """The recording that a job was to write into is deleted, or is being deleted."""

    def __init__(self) -> None:
        super().__init__(DELETED)


@contextmanager
def working(moment: Path) -> Iterator[Callable[[], bool]]:
    """Inside it the caller may write in the folder ``moment``; it is given what to ask, as it goes, whether to stop (a deletion waits). Raises
    ``Deleted`` where the recording is gone or going."""
    with _change:
        if _clearing[moment] or not moment.is_dir() or (moment / MARK).exists():
            raise Deleted
        _working[moment] += 1
    try:
        yield lambda: _clearing[moment] > 0
    finally:
        with _change:
            _working[moment] -= 1
            _change.notify_all()


def held(work: Callable[..., R]) -> Callable[..., R]:
    """``work(vault, date, moment_id, ...)``, which writes in the moment, done inside ``working``; a moment that is not there is its own to say."""

    @wraps(work)
    def run(vault: Vault, date: str, moment_id: str, *args: object, **more: object) -> R:
        moment = vault.day_path(date) / "moments" / moment_id
        if not moment.is_dir():
            return work(vault, date, moment_id, *args, **more)
        with working(moment):
            return work(vault, date, moment_id, *args, **more)

    return run


@contextmanager
def cleared(moments: Collection[Path]) -> Iterator[set[Path]]:
    """Inside it no job begins in ``moments``, and those that were in them have stopped; it is given the ones that still have one after ``STOP_S``.
    Not to be entered with the vault's lock held: a job that is told to stop may need it to."""
    with _change:
        _clearing.update(moments)
        _change.wait_for(lambda: not any(_working[m] for m in moments), STOP_S)
        busy = {m for m in moments if _working[m]}
    try:
        yield busy
    finally:
        with _change:
            _clearing.subtract(moments)
