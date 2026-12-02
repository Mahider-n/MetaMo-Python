"""JSON writes shared by evidence, scheduler and feedback persistence."""
import json
import os
from pathlib import Path


def write_json(path, data):
    """Write indented JSON and flush the file contents to durable storage."""
    
    with Path(path).open("w", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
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
    """Write a temporary JSON file and durably replace the destination. """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    write_json(temporary, data)
    temporary.replace(path)
    fsync_dir(path.parent)
