"""Export a dense tanh network to Dyne's model file `.dynm` (version 1), read by Dyne's `mlp-core`.

Layout (Dyne `crates/mlp-core`, all little-endian): magic b"DYNM"; version u16 = 1; flags u16 (0: 64-bit weights, no
output clip); input dimension u32; number of layers u32; total parameters u32; reserved u32 = 0; then per layer
(op u32 = 1 dense, in u32, out u32, activation u32: 1 tanh, 0 none); then per layer the weights W[out][in] row by row and
the biases b[out], as f64. Input and output scaling are not in the file: they are written beside it as JSON, so that
the network's arithmetic is the same in stokes and in Dyne (design record, H3d).

Written by an AI assistant (Claude Code).
"""

from __future__ import annotations

import json
import struct

import numpy as np

from stokes.models import MLP

MAGIC = b"DYNM"
VERSION = 1
OP_DENSE = 1
ACT_NONE, ACT_TANH = 0, 1


def to_dynm(net: MLP) -> bytes:
    layers = list(zip(net.weights, net.biases))
    n_params = sum(w.size + b.size for w, b in layers)
    out = bytearray(MAGIC)
    out += struct.pack("<HHIIII", VERSION, 0, net.widths[0], len(layers), n_params, 0)
    for i, (w, _) in enumerate(layers):
        act = ACT_TANH if i < len(layers) - 1 else ACT_NONE
        out += struct.pack("<IIII", OP_DENSE, w.shape[0], w.shape[1], act)
    for w, b in layers:
        out += np.ascontiguousarray(np.asarray(w, dtype="<f8").T).tobytes()  # stokes keeps W[in][out]
        out += np.asarray(b, dtype="<f8").tobytes()
    return bytes(out)


def from_dynm(data: bytes) -> MLP:
    if data[:4] != MAGIC:
        raise ValueError("not a .dynm file")
    version, flags, n_in, n_layers, n_params, _ = struct.unpack_from("<HHIIII", data, 4)
    if version != VERSION or flags != 0:
        raise ValueError("only version 1 with 64-bit weights and no clip is read here")
    descs = [struct.unpack_from("<IIII", data, 24 + 16 * l) for l in range(n_layers)]
    widths = [n_in] + [d[2] for d in descs]
    net = MLP(widths)
    off = 24 + 16 * n_layers
    for l, (op, a, b, _) in enumerate(descs):
        if op != OP_DENSE:
            raise ValueError("only dense layers")
        w = np.frombuffer(data, dtype="<f8", count=a * b, offset=off).reshape(b, a).T.copy()
        off += 8 * a * b
        bias = np.frombuffer(data, dtype="<f8", count=b, offset=off).copy()
        off += 8 * b
        net.weights[l], net.biases[l] = w, bias
    if off != len(data) or sum(w.size + b.size for w, b in zip(net.weights, net.biases)) != n_params:
        raise ValueError("size mismatch")
    return net


def write(path: str, net: MLP, scale_in: np.ndarray, scale_out: float) -> None:
    """Writes `path` (.dynm) and `path + ".json"` with the scaling applied outside the network."""
    with open(path, "wb") as f:
        f.write(to_dynm(net))
    with open(path + ".json", "w") as f:
        json.dump({"scale_in": [float(v) for v in np.asarray(scale_in)], "scale_out": float(scale_out),
                   "inputs": "x / scale_in", "outputs": "y * scale_out", "written_by": "stokes (AI assistant)"}, f)
