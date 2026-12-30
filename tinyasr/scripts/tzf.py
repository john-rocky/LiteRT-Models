"""The author's own model files (.tzf): integer weights with one scale for every group of a row, and 32-bit floats."""
import struct

import numpy as np


class Codes:
    """Integer weights: codes [rows, padded row], scales [rows, groups]."""

    def __init__(self, dims, bits, group, codes, scales):
        self.dims, self.bits, self.group, self.codes, self.scales = dims, bits, group, codes, scales

    def floats(self):
        w = (self.codes.reshape(self.dims[0], -1, self.group) * self.scales[:, :, None]).reshape(self.dims[0], -1)
        return w[:, : int(np.prod(self.dims[1:]))].reshape(self.dims).astype(np.float32)


def read(path):
    """(settings, text settings, {name: array or Codes}, pieces)"""
    b, at = open(path, "rb").read(), 4
    assert b[:4] in (b"TZF3", b"TZF4", b"TZF5", b"TZF6", b"TZF7")

    def num(f):
        nonlocal at
        v = struct.unpack_from("<" + f, b, at)[0]
        at += struct.calcsize(f)
        return v

    def string():
        nonlocal at
        n = num("H")
        at += n
        return b[at - n : at].decode()

    def block(n):
        nonlocal at
        at += -at % 4
        at += n
        return b[at - n : at]

    config = {}
    for _ in range(num("I")):
        k = string()
        config[k] = num("i")
    text = {}
    for _ in range(num("I")):
        k = string()
        text[k] = string()
    out = {}
    for _ in range(num("I")):
        name, integer = string(), num("B") == 1
        dims = [num("I") for _ in range(num("B"))]
        n = int(np.prod(dims)) if dims else 1
        if not integer:
            out[name] = np.frombuffer(block(4 * n), "<f4").reshape(dims)
            continue
        bits, group, kind = num("B"), num("I"), num("B")
        rows, row = dims[0], -(-(n // dims[0]) // group) * group
        raw = np.frombuffer(block(rows * row if bits == 8 else (rows * row + 1) // 2), np.uint8)
        codes = raw.view(np.int8) if bits == 8 else np.stack((raw & 15, raw >> 4), 1).reshape(-1)[: rows * row].astype(np.int8) - 8
        k = rows * row // group
        scales = np.frombuffer(block(k * (2 if kind == 1 else 4)), "<f2" if kind == 1 else "<f4").astype(np.float32)
        out[name] = Codes(dims, bits, group, codes.reshape(rows, row), scales.reshape(rows, -1))
    return config, text, out, [string() for _ in range(num("I"))]
