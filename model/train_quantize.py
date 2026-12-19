#!/usr/bin/env python3
"""Train a tiny CNN on 8x8 digits (numpy only), quantize it to int8 and export C headers.

Network (NHWC):
  input 8x8x1  -> conv1 3x3 same pad, 8 ch (K=9, zero-padded to 12) -> ReLU
               -> conv2 3x3 valid,    16 ch (K=72)                  -> ReLU
               -> maxpool 2x2 -> 3x3x16 = 144 -> FC 10 (int32 logits)

Quantization: post-training, symmetric, int8 weights (per output channel),
int8 activations (per tensor, calibrated on training data), int32 bias,
fixed-point requantization  out = clamp((acc * M + 2^23) >> 24).

A bit-exact integer reference model is run here; the RISC-V binaries must
reproduce its int32 logits exactly.
"""
import os
import sys
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "sw", "gen")
os.makedirs(OUT, exist_ok=True)
N_EMBED = 100          # test images embedded in the firmware
SHIFT = 24
rng = np.random.default_rng(0)

# ------------------------------------------------------------------ data
d = load_digits()
X = (d.images.astype(np.float32))[..., None]            # (N,8,8,1), 0..16
y = d.target.astype(np.int64)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)


# ------------------------------------------------------------------ helpers
def im2col(x, k, pad):
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad), (0, 0)))
    n, h, w, c = x.shape
    ho, wo = h - k + 1, w - k + 1
    cols = [x[:, ky:ky + ho, kx:kx + wo, :] for ky in range(k) for kx in range(k)]
    return np.concatenate(cols, axis=-1)                 # (N,Ho,Wo,k*k*C), order (ky,kx,c)


def col2im(dcol, shape, k, pad):
    n, h, w, c = shape
    hp, wp = h + 2 * pad, w + 2 * pad
    ho, wo = hp - k + 1, wp - k + 1
    dx = np.zeros((n, hp, wp, c), dcol.dtype)
    i = 0
    for ky in range(k):
        for kx in range(k):
            dx[:, ky:ky + ho, kx:kx + wo, :] += dcol[..., i * c:(i + 1) * c]
            i += 1
    return dx[:, pad:pad + h, pad:pad + w, :] if pad else dx


def pool2(a):
    n, h, w, c = a.shape
    return a.reshape(n, h // 2, 2, w // 2, 2, c).max(axis=(2, 4))


def pad12(p):
    return np.concatenate([p, np.zeros(p.shape[:-1] + (3,), p.dtype)], axis=-1)


# ------------------------------------------------------------------ float model
def he(shape, fan_in):
    return (rng.standard_normal(shape) * np.sqrt(2.0 / fan_in)).astype(np.float32)


P = {
    "W1": he((12, 8), 9), "b1": np.zeros(8, np.float32),
    "W2": he((72, 16), 72), "b2": np.zeros(16, np.float32),
    "W3": he((144, 10), 144), "b3": np.zeros(10, np.float32),
}
P["W1"][9:] = 0.0                                         # padded rows stay zero


def forward(x, P, keep=False):
    p1 = pad12(im2col(x / 16.0, 3, 1))
    z1 = p1 @ P["W1"] + P["b1"]; a1 = np.maximum(z1, 0)
    p2 = im2col(a1, 3, 0)
    z2 = p2 @ P["W2"] + P["b2"]; a2 = np.maximum(z2, 0)
    pl = pool2(a2); f = pl.reshape(len(x), -1)
    lg = f @ P["W3"] + P["b3"]
    if keep:
        return lg, dict(p1=p1, a1=a1, p2=p2, a2=a2, pl=pl, f=f, x=x)
    return lg


def train(epochs=70, bs=64, lr=3e-3):
    m = {k: np.zeros_like(v) for k, v in P.items()}
    v2 = {k: np.zeros_like(v) for k, v in P.items()}
    t = 0
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for s in range(0, len(idx), bs):
            b = idx[s:s + bs]
            xb, yb = Xtr[b], ytr[b]
            lg, c = forward(xb, P, keep=True)
            e = np.exp(lg - lg.max(1, keepdims=True)); pr = e / e.sum(1, keepdims=True)
            dl = pr; dl[np.arange(len(b)), yb] -= 1; dl /= len(b)
            g = {}
            g["W3"] = c["f"].T @ dl; g["b3"] = dl.sum(0)
            df = (dl @ P["W3"].T).reshape(c["pl"].shape)
            # maxpool backward
            a2 = c["a2"]; n, h, w, ch = a2.shape
            a2r = a2.reshape(n, 3, 2, 3, 2, ch)
            mask = (a2r == c["pl"][:, :, None, :, None, :])
            mask = mask / mask.sum(axis=(2, 4), keepdims=True)
            da2 = (mask * df[:, :, None, :, None, :]).reshape(a2.shape)
            dz2 = da2 * (a2 > 0)
            p2 = c["p2"].reshape(-1, 72)
            g["W2"] = p2.T @ dz2.reshape(-1, 16); g["b2"] = dz2.sum((0, 1, 2))
            dp2 = dz2 @ P["W2"].T
            da1 = col2im(dp2, c["a1"].shape, 3, 0)
            dz1 = da1 * (c["a1"] > 0)
            g["W1"] = c["p1"].reshape(-1, 12).T @ dz1.reshape(-1, 8); g["b1"] = dz1.sum((0, 1, 2))
            g["W1"][9:] = 0
            t += 1
            for k in P:
                m[k] = 0.9 * m[k] + 0.1 * g[k]
                v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
                P[k] -= (lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v2[k] / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
        if ep % 10 == 9 or ep == epochs - 1:
            acc = (forward(Xte, P).argmax(1) == yte).mean()
            print(f"epoch {ep+1:3d}  test acc {acc*100:.2f}%")
    return P


train()
facc = (forward(Xte, P).argmax(1) == yte).mean()

# ------------------------------------------------------------------ quantize
_, c = forward(Xtr, P, keep=True)
S_IN = 1.0 / 127.0                                         # input scale (x/16 in 0..1)
s_a1 = np.percentile(c["a1"], 99.9) / 127.0
s_a2 = np.percentile(c["a2"], 99.9) / 127.0


def quant_layer(W, b, s_in, s_out, kvalid=None):
    """W: (K, OC) float -> int8 (OC, K) row-major, bias int32, requant multiplier."""
    sw = np.abs(W).max(axis=0) / 127.0
    sw = np.where(sw == 0, 1.0, sw)
    Wq = np.clip(np.round(W / sw), -127, 127).astype(np.int8).T.copy()   # (OC,K)
    bq = np.round(b / (s_in * sw)).astype(np.int32)
    M = None
    if s_out is not None:
        M = np.round(s_in * sw / s_out * (1 << SHIFT)).astype(np.int32)
    return Wq, bq, M


W1q, b1q, M1 = quant_layer(P["W1"], P["b1"], S_IN, s_a1)
W2q, b2q, M2 = quant_layer(P["W2"], P["b2"], s_a1, s_a2)
W3q, b3q, _ = quant_layer(P["W3"], P["b3"], s_a2, None)


def requant(acc, M):
    r = (acc.astype(np.int64) * M.astype(np.int64) + (1 << (SHIFT - 1))) >> SHIFT
    return np.clip(r, 0, 127).astype(np.int8)               # ReLU fused (lower clamp = 0)


def quantize_input(x):
    return np.clip(np.round(x / 16.0 * 127.0), 0, 127).astype(np.int8)


def int_forward(xq):
    """Bit-exact integer reference. xq: (N,8,8,1) int8 -> int32 logits (N,10)."""
    p1 = pad12(im2col(xq, 3, 1)).astype(np.int32)
    acc1 = p1 @ W1q.T.astype(np.int32) + b1q
    a1 = requant(acc1, M1)
    p2 = im2col(a1, 3, 0).astype(np.int32)
    acc2 = p2 @ W2q.T.astype(np.int32) + b2q
    a2 = requant(acc2, M2)
    f = pool2(a2).reshape(len(xq), -1).astype(np.int32)
    return f @ W3q.T.astype(np.int32) + b3q


xq_te = quantize_input(Xte)
lg_q = int_forward(xq_te)
qacc = (lg_q.argmax(1) == yte).mean()
print(f"float test acc  : {facc*100:.2f}%  ({len(Xte)} images)")
print(f"int8  test acc  : {qacc*100:.2f}%  (bit-exact integer reference)")

# ------------------------------------------------------------------ export
emb_x = xq_te[:N_EMBED]
emb_y = yte[:N_EMBED]
emb_gold = lg_q[:N_EMBED]
np.savetxt(os.path.join(OUT, "golden_logits.txt"), emb_gold, fmt="%d")
np.savetxt(os.path.join(OUT, "labels.txt"), emb_y, fmt="%d")
with open(os.path.join(OUT, "accuracy.txt"), "w") as fh:
    fh.write(f"float_test_acc {facc:.4f}\nint8_test_acc {qacc:.4f}\nn_test {len(Xte)}\n"
             f"int8_acc_on_embedded {(emb_gold.argmax(1) == emb_y).mean():.4f}\nn_embedded {N_EMBED}\n")


def carr(name, a, ctype, align=True):
    flat = a.reshape(-1)
    body = ", ".join(str(int(v)) for v in flat)
    al = " __attribute__((aligned(4)))" if align else ""
    return f"static const {ctype} {name}[{flat.size}]{al} = {{{body}}};\n"


with open(os.path.join(OUT, "model_data.h"), "w") as f:
    f.write("/* generated by model/train_quantize.py - do not edit */\n#include <stdint.h>\n")
    f.write(f"#define REQ_SHIFT {SHIFT}\n")
    for nm, W, b, M in (("1", W1q, b1q, M1), ("2", W2q, b2q, M2), ("3", W3q, b3q, None)):
        f.write(carr(f"w{nm}", W, "int8_t"))
        f.write(carr(f"b{nm}", b, "int32_t"))
        if M is not None:
            f.write(carr(f"m{nm}", M, "int32_t"))

with open(os.path.join(OUT, "test_data.h"), "w") as f:
    f.write("/* generated by model/train_quantize.py - do not edit */\n#include <stdint.h>\n")
    f.write(f"#define N_TEST {N_EMBED}\n")
    f.write(carr("test_x", emb_x, "int8_t"))
    f.write(carr("test_y", emb_y.astype(np.uint8), "uint8_t", align=False))
print("exported headers to", os.path.abspath(OUT))
