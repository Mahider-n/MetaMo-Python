"""JSON writes shared by evidence, scheduler and feedback persistence."""
import os
from pathlib import Path

from integration.lander.shared.contracts import canonical


def write_json(path, data):
    """Write canonical JSON and flush the file contents to durable storage."""
    with Path(path).open("w", encoding="utf-8") as stream:
        stream.write(canonical(data) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def fsync_dir(path):
    """Flush directory metadata and close its descriptor even if syncing fails."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_json(path, data):
    """Write a temporary JSON file and durably replace the destination.

    Callers must enforce single-writer ownership of the destination.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    write_json(temporary, data)
    temporary.replace(path)
    fsync_dir(path.parent)
