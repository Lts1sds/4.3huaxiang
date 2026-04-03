import json
import sys

import numpy as np


def sigmoid(x):
    x = np.clip(x, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-x))


def solve():
    raw = sys.stdin.read().strip()
    if not raw:
        return
    data = json.loads(raw)

    wx = np.array(data["Wx"], dtype=np.float64)
    wh = np.array(data["Wh"], dtype=np.float64)
    b = np.array(data["b"], dtype=np.float64)
    h = np.array(data["h0"], dtype=np.float64)
    x_seq = np.array(data["X"], dtype=np.float64)

    hidden_size = h.shape[0]

    wxr = wx[:, :hidden_size]
    wxz = wx[:, hidden_size : 2 * hidden_size]
    wxh = wx[:, 2 * hidden_size :]

    whr = wh[:, :hidden_size]
    whz = wh[:, hidden_size : 2 * hidden_size]
    whh = wh[:, 2 * hidden_size :]

    br = b[:hidden_size]
    bz = b[hidden_size : 2 * hidden_size]
    bh = b[2 * hidden_size :]

    for x in x_seq:
        r = sigmoid(x @ wxr + h @ whr + br)
        z = sigmoid(x @ wxz + h @ whz + bz)
        h_tilde = np.tanh(x @ wxh + (r * h) @ whh + bh)
        h = (1.0 - z) * h + z * h_tilde

    result = "[" + ", ".join(f"{float(v):.6f}" for v in h) + "]"
    sys.stdout.write(result)


if __name__ == "__main__":
    solve()
