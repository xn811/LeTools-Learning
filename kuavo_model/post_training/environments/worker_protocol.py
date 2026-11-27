"""Trusted local subprocess IPC only; never expose pickle over a network."""

import pickle
import struct


MAX_PACKET_BYTES = 128 * 1024 * 1024


def _read_exact(stream, count):
    parts = []
    while count:
        part = stream.read(count)
        if not part:
            raise EOFError("Rollout worker pipe closed")
        parts.append(part)
        count -= len(part)
    return b"".join(parts)


def receive_packet(stream):
    size = struct.unpack("!Q", _read_exact(stream, 8))[0]
    if not 0 < size <= MAX_PACKET_BYTES:
        raise ValueError("Invalid local worker packet size")
    return pickle.loads(_read_exact(stream, size))


def send_packet(stream, value):
    data = pickle.dumps(value, protocol=5)
    if len(data) > MAX_PACKET_BYTES:
        raise ValueError("Local worker packet is too large")
    for block in (struct.pack("!Q", len(data)), data):
        remaining = memoryview(block)
        while remaining:
            written = stream.write(remaining)
            if written is None or written <= 0:
                raise EOFError("Rollout worker pipe stopped accepting data")
            remaining = remaining[written:]
    stream.flush()
