"""Keep the engine's result and preprocessing state out of native workspaces."""

from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

RUN_MARKER = ".boltz2-opt-run.json"
RECORD_MARKER = ".boltz-record-v1"


class OutputConflict(RuntimeError):
    """The requested output root already belongs to another invocation."""


def _lock(stream, *, release=False):
    """Nonblocking OS exclusion; do not silently substitute an advisory flag."""
    import errno
    import os

    try:
        if os.name == "nt":
            import msvcrt

            stream.seek(0)
            msvcrt.locking(
                stream.fileno(), msvcrt.LK_UNLCK if release else msvcrt.LK_NBLCK, 1
            )
        else:
            import fcntl

            fcntl.flock(
                stream.fileno(), fcntl.LOCK_UN if release else fcntl.LOCK_EX | fcntl.LOCK_NB
            )
    except OSError as exc:
        if not release and exc.errno in {errno.EACCES, errno.EAGAIN}:
            raise BlockingIOError(exc.errno, "Result admission lock is held") from exc
        raise


def _lock_path(root, stem):
    return root / f".boltz-record-v1-{stem}.lock"


def _probe_record_output(root, stem):
    """Legacy only inspects existing admission state; it creates no files."""
    if (root / f"boltz_results_{stem}" / RECORD_MARKER).exists():
        raise OutputConflict(
            "This result uses record-v1. Choose a separate legacy output directory."
        )
    path = _lock_path(root, stem)
    try:
        stream = path.open("r+b")
    except FileNotFoundError:
        return
    with stream:
        try:
            _lock(stream)
        except BlockingIOError as exc:
            raise OutputConflict(
                f"{root / ('boltz_results_' + stem)} is in use by record-v1."
            ) from exc
        except (OSError, ImportError):
            # On a filesystem without OS locking, retain legacy behavior.
            return
        else:
            _lock(stream, release=True)
    if (root / f"boltz_results_{stem}" / RECORD_MARKER).exists():
        raise OutputConflict(
            "This result uses record-v1. Choose a separate legacy output directory."
        )


@contextmanager
def record_output(root: Path, stem: str):
    """Hold admission for one native result, through publication and worker joins."""
    root = root.expanduser().resolve()
    if (root / RUN_MARKER).exists():
        raise OutputConflict(f"{root} belongs to a boltz2-opt run.")
    root.mkdir(parents=True, exist_ok=True)
    with _lock_path(root, stem).open("a+b") as stream:
        try:
            # Windows byte-range locks require a byte in the file.
            if stream.seek(0, 2) == 0:
                stream.write(b"\0")
                stream.flush()
            _lock(stream)
        except (OSError, ImportError) as exc:
            raise OutputConflict(
                f"Cannot acquire record-v1 result lock: {exc}"
            ) from exc
        try:
            if (root / RUN_MARKER).exists():
                raise OutputConflict(f"{root} belongs to a boltz2-opt run.")
            result = root / f"boltz_results_{stem}"
            try:
                result.mkdir()
            except FileExistsError:
                if not (result / RECORD_MARKER).is_dir():
                    raise OutputConflict(
                        f"{result} has no record-v1 marker. Choose a fresh result directory. "
                        "For a genuinely empty abandoned directory, verify its previous owner "
                        "has stopped before removing it manually."
                    ) from None
            else:
                # Never rename over or remove another invocation's directory.
                (result / RECORD_MARKER).mkdir()
            if (root / RUN_MARKER).exists():
                raise OutputConflict(f"{root} belongs to a boltz2-opt run.")
            yield result
        finally:
            _lock(stream, release=True)


def reserve_engine_output(out_dir: str | Path, mode: str) -> Path:
    """Claim a fresh prediction root before staging or dispatching the engine."""
    from .contract import CONTRACT_PATH, digest

    root = Path(out_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    marker = root / RUN_MARKER
    try:
        claim = marker.open("x", encoding="utf-8")
    except FileExistsError as error:
        message = f"{root} already has an engine run. Choose a fresh output directory."
        raise OutputConflict(message) from error

    try:
        with claim:
            occupied = next(
                (
                    entry.name
                    for entry in root.iterdir()
                    if entry.name in {"by_seed", "_kit"}
                    or entry.name.startswith("boltz_results_")
                    or entry.name.endswith("_worker.log")
                ),
                None,
            )
            if occupied is not None:
                message = (
                    f"{root} already contains prediction state ({occupied}). "
                    "Choose a fresh output directory."
                )
                raise OutputConflict(message)
            json.dump(
                {"mode": mode, "source_contract_sha256": digest(CONTRACT_PATH)}, claim
            )
            claim.write("\n")
    except BaseException:
        marker.unlink()
        raise
    return root


def prepare_native_output(root: Path, stem: str) -> Path:
    """Set up a native result path while honoring an engine's root claim."""
    marker = root / RUN_MARKER
    message = (
        f"{root} belongs to a boltz2-opt run. "
        "Choose a separate output directory for boltz predict."
    )
    if marker.exists():
        raise OutputConflict(message)
    _probe_record_output(root, stem)

    # Publish the result directory before rechecking the marker. If the
    # engine marks the root first, we stop. If this directory appears first,
    # the engine's existing-result check prevents it from starting.
    result = root / f"boltz_results_{stem}"
    try:
        result.mkdir(parents=True)
    except FileExistsError:
        if not result.is_dir():
            raise
        created = False
    else:
        created = True

    if marker.exists():
        if created:
            try:
                result.rmdir()
            except OSError:
                # Another native caller or external writer may hold the path.
                pass
        raise OutputConflict(message)
    _probe_record_output(root, stem)
    return result
