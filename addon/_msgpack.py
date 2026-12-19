"""Pure-Python zero-dependency MessagePack encoder and decoder.

Implements the complete MessagePack specification for all wire types used by the
NPR Render Engine IPC channel, including O(1) bulk bytes/memoryview packing.
"""

from __future__ import annotations

import struct
from typing import Any


class MsgPackError(ValueError):
    """Raised on malformed MessagePack payloads or unsupported types."""


def _encode_int(v: int, out: bytearray) -> None:
    if 0 <= v <= 0x7F:
        out.append(v)
    elif -32 <= v < 0:
        out.append(v & 0xFF)
    elif 0 <= v <= 0xFF:
        out.extend((0xCC, v))
    elif 0 <= v <= 0xFFFF:
        out.append(0xCD)
        out.extend(struct.pack(">H", v))
    elif 0 <= v <= 0xFFFFFFFF:
        out.append(0xCE)
        out.extend(struct.pack(">I", v))
    elif 0 <= v <= 0xFFFFFFFFFFFFFFFF:
        out.append(0xCF)
        out.extend(struct.pack(">Q", v))
    elif -128 <= v < 0:
        out.append(0xD0)
        out.extend(struct.pack(">b", v))
    elif -32768 <= v < 0:
        out.append(0xD1)
        out.extend(struct.pack(">h", v))
    elif -2147483648 <= v < 0:
        out.append(0xD2)
        out.extend(struct.pack(">i", v))
    elif -9223372036854775808 <= v < 0:
        out.append(0xD3)
        out.extend(struct.pack(">q", v))
    else:
        raise MsgPackError(f"Integer out of 64-bit MessagePack range: {v}")


def _encode_bytes(data: bytes | bytearray | memoryview, out: bytearray) -> None:
    n = len(data)
    if n <= 0xFF:
        out.extend((0xC4, n))
    elif n <= 0xFFFF:
        out.append(0xC5)
        out.extend(struct.pack(">H", n))
    elif n <= 0xFFFFFFFF:
        out.append(0xC6)
        out.extend(struct.pack(">I", n))
    else:
        raise MsgPackError(f"Binary payload too large: {n}")
    out.extend(data)


def _encode_str(s: str, out: bytearray) -> None:
    b = s.encode("utf-8")
    n = len(b)
    if n <= 31:
        out.append(0xA0 | n)
    elif n <= 0xFF:
        out.extend((0xD9, n))
    elif n <= 0xFFFF:
        out.append(0xDA)
        out.extend(struct.pack(">H", n))
    elif n <= 0xFFFFFFFF:
        out.append(0xDB)
        out.extend(struct.pack(">I", n))
    else:
        raise MsgPackError(f"String too long: {n}")
    out.extend(b)


def _encode_obj(obj: Any, out: bytearray) -> None:
    if obj is None:
        out.append(0xC0)
    elif isinstance(obj, bool):
        out.append(0xC3 if obj else 0xC2)
    elif isinstance(obj, int):
        _encode_int(obj, out)
    elif isinstance(obj, float):
        out.append(0xCB)
        out.extend(struct.pack(">d", obj))
    elif isinstance(obj, str):
        _encode_str(obj, out)
    elif isinstance(obj, (bytes, bytearray, memoryview)):
        _encode_bytes(obj, out)
    elif isinstance(obj, (list, tuple)):
        n = len(obj)
        if n <= 15:
            out.append(0x90 | n)
        elif n <= 0xFFFF:
            out.append(0xDC)
            out.extend(struct.pack(">H", n))
        elif n <= 0xFFFFFFFF:
            out.append(0xDD)
            out.extend(struct.pack(">I", n))
        else:
            raise MsgPackError(f"Array too large: {n}")
        for item in obj:
            _encode_obj(item, out)
    elif isinstance(obj, dict):
        n = len(obj)
        if n <= 15:
            out.append(0x80 | n)
        elif n <= 0xFFFF:
            out.append(0xDE)
            out.extend(struct.pack(">H", n))
        elif n <= 0xFFFFFFFF:
            out.append(0xDF)
            out.extend(struct.pack(">I", n))
        else:
            raise MsgPackError(f"Map too large: {n}")
        for k, v in obj.items():
            _encode_obj(k, out)
            _encode_obj(v, out)
    else:
        raise MsgPackError(f"Unsupported type for MessagePack: {type(obj)!r}")


def packb(obj: Any) -> bytes:
    """Serialize a Python object into MessagePack bytes."""
    out = bytearray()
    _encode_obj(obj, out)
    return bytes(out)


def _need(buf: memoryview, pos: int, n: int) -> None:
    if n < 0 or pos + n > len(buf):
        raise MsgPackError("Unexpected EOF in MessagePack stream")


def _decode_str_bytes(buf: memoryview, pos: int, n: int) -> tuple[str, int]:
    _need(buf, pos, n)
    end = pos + n
    try:
        return bytes(buf[pos:end]).decode("utf-8"), end
    except UnicodeDecodeError as exc:
        raise MsgPackError(f"Invalid UTF-8 in MessagePack string: {exc}") from exc


def _decode_at(buf: memoryview, pos: int) -> tuple[Any, int]:
    _need(buf, pos, 1)
    b = buf[pos]
    pos += 1

    if b <= 0x7F:
        return b, pos
    if b >= 0xE0:
        return b - 256, pos
    if (b & 0xF0) == 0x80:
        return _decode_map(buf, pos, b & 0x0F)
    if (b & 0xF0) == 0x90:
        return _decode_array(buf, pos, b & 0x0F)
    if (b & 0xE0) == 0xA0:
        return _decode_str_bytes(buf, pos, b & 0x1F)

    if b == 0xC0:
        return None, pos
    if b == 0xC2:
        return False, pos
    if b == 0xC3:
        return True, pos
    if b == 0xC4:
        _need(buf, pos, 1)
        n = buf[pos]
        pos += 1
        _need(buf, pos, n)
        return bytes(buf[pos:pos + n]), pos + n
    if b == 0xC5:
        _need(buf, pos, 2)
        (n,) = struct.unpack_from(">H", buf, pos)
        pos += 2
        _need(buf, pos, n)
        return bytes(buf[pos:pos + n]), pos + n
    if b == 0xC6:
        _need(buf, pos, 4)
        (n,) = struct.unpack_from(">I", buf, pos)
        pos += 4
        _need(buf, pos, n)
        return bytes(buf[pos:pos + n]), pos + n
    if b == 0xCA:
        _need(buf, pos, 4)
        (v,) = struct.unpack_from(">f", buf, pos)
        return v, pos + 4
    if b == 0xCB:
        _need(buf, pos, 8)
        (v,) = struct.unpack_from(">d", buf, pos)
        return v, pos + 8
    if b == 0xCC:
        _need(buf, pos, 1)
        return buf[pos], pos + 1
    if b == 0xCD:
        _need(buf, pos, 2)
        (v,) = struct.unpack_from(">H", buf, pos)
        return v, pos + 2
    if b == 0xCE:
        _need(buf, pos, 4)
        (v,) = struct.unpack_from(">I", buf, pos)
        return v, pos + 4
    if b == 0xCF:
        _need(buf, pos, 8)
        (v,) = struct.unpack_from(">Q", buf, pos)
        return v, pos + 8
    if b == 0xD0:
        _need(buf, pos, 1)
        (v,) = struct.unpack_from(">b", buf, pos)
        return v, pos + 1
    if b == 0xD1:
        _need(buf, pos, 2)
        (v,) = struct.unpack_from(">h", buf, pos)
        return v, pos + 2
    if b == 0xD2:
        _need(buf, pos, 4)
        (v,) = struct.unpack_from(">i", buf, pos)
        return v, pos + 4
    if b == 0xD3:
        _need(buf, pos, 8)
        (v,) = struct.unpack_from(">q", buf, pos)
        return v, pos + 8
    if b == 0xD9:
        _need(buf, pos, 1)
        n = buf[pos]
        pos += 1
        return _decode_str_bytes(buf, pos, n)
    if b == 0xDA:
        _need(buf, pos, 2)
        (n,) = struct.unpack_from(">H", buf, pos)
        pos += 2
        return _decode_str_bytes(buf, pos, n)
    if b == 0xDB:
        _need(buf, pos, 4)
        (n,) = struct.unpack_from(">I", buf, pos)
        pos += 4
        return _decode_str_bytes(buf, pos, n)
    if b == 0xDC:
        _need(buf, pos, 2)
        (n,) = struct.unpack_from(">H", buf, pos)
        return _decode_array(buf, pos + 2, n)
    if b == 0xDD:
        _need(buf, pos, 4)
        (n,) = struct.unpack_from(">I", buf, pos)
        return _decode_array(buf, pos + 4, n)
    if b == 0xDE:
        _need(buf, pos, 2)
        (n,) = struct.unpack_from(">H", buf, pos)
        return _decode_map(buf, pos + 2, n)
    if b == 0xDF:
        _need(buf, pos, 4)
        (n,) = struct.unpack_from(">I", buf, pos)
        return _decode_map(buf, pos + 4, n)

    raise MsgPackError(f"Unsupported MessagePack tag byte: 0x{b:02X}")


def _decode_array(buf: memoryview, pos: int, count: int) -> tuple[list[Any], int]:
    items = []
    for _ in range(count):
        val, pos = _decode_at(buf, pos)
        items.append(val)
    return items, pos


def _decode_map(buf: memoryview, pos: int, count: int) -> tuple[dict[Any, Any], int]:
    out = {}
    for _ in range(count):
        key, pos = _decode_at(buf, pos)
        val, pos = _decode_at(buf, pos)
        out[key] = val
    return out, pos


def unpackb(data: bytes | bytearray | memoryview) -> Any:
    """Deserialize MessagePack bytes into Python objects."""
    mv = memoryview(data)
    val, end = _decode_at(mv, 0)
    if end != len(mv):
        raise MsgPackError(f"Trailing bytes after MessagePack value: {len(mv) - end}")
    return val
