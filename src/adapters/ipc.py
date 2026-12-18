# Author: David Li, SISHK

"""Small length-prefixed pickle frame protocol for model worker processes."""

from __future__ import annotations

import pickle
import queue
import struct
import threading


def write_frame(stream, payload) -> None:
    data = pickle.dumps(payload, protocol=5)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


def read_frame(stream):
    header = stream.read(4)
    if len(header) < 4:
        raise EOFError("worker pipe closed")
    size = struct.unpack("!I", header)[0]
    data = stream.read(size)
    if len(data) < size:
        raise EOFError("worker pipe closed")
    return pickle.loads(data)


def read_with_timeout(stream, timeout: float):
    """Read one frame, raising ``TimeoutError`` if it never arrives."""
    result: queue.Queue = queue.Queue()

    def reader() -> None:
        try:
            result.put(read_frame(stream))
        except Exception as exc:  # noqa: BLE001 - forwarded to the caller
            result.put(exc)

    threading.Thread(target=reader, daemon=True).start()
    try:
        value = result.get(timeout=timeout)
    except queue.Empty as exc:
        raise TimeoutError("model worker timed out") from exc
    if isinstance(value, Exception):
        raise value
    return value
