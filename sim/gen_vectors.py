#!/usr/bin/env python3
"""Golden vectors for kv_cache_decompressor alone (asym64 frames).
Writes frames.hex (tlast flag + 32-bit word per line) and expected.hex (tlast + FP16).
Headers: compressor-made blocks of KV-like data, plus arbitrary scale/zero-point bit
patterns (subnormal and negative zero-points, negative and subnormal scales, +/-0,
Inf/NaN, the 65504 corners). Golden = dequantize_blocks() in sw/scale_calculator.py.
  python3 gen_vectors.py [nframes] [outdir]"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "sw"))
import scale_calculator as sc

nframes = int(sys.argv[1]) if len(sys.argv) > 1 else 400
outdir = sys.argv[2] if len(sys.argv) > 2 else "."
rng = np.random.default_rng(1234)

n_real = nframes // 2
x = sc.selftest_blocks(n_real + 12, rng)[:n_real]
s, z, q = sc.quantize_blocks(x)
sb, zb = s.view(np.uint16), z.view(np.uint16)
n_art = nframes - n_real
corner = [0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x0400, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00,
          0x7E00, 0x3C00, 0xBC00, 0x2118, 0x7091]
asb = rng.integers(0, 0x10000, n_art).astype(np.uint16)
azb = rng.integers(0, 0x10000, n_art).astype(np.uint16)
asb[: n_art // 3] &= 0x7FFF
azb[n_art // 3: 2 * n_art // 3] &= 0x83FF                 # subnormal zero-points
for i, c in enumerate(corner):
    for j, d in enumerate(corner):
        k = i * len(corner) + j
        if k < n_art:
            asb[k], azb[k] = c, d
aq = rng.integers(0, 16, (n_art, 64)).astype(np.uint8)
aq[:16, :16] = np.arange(16)
sb = np.concatenate([sb, asb]); zb = np.concatenate([zb, azb]); q = np.vstack([q, aq])
perm = rng.permutation(nframes); sb, zb, q = sb[perm], zb[perm], q[perm]

frames = sc.pack_frames(sb.view(np.float16), zb.view(np.float16), q).reshape(-1)
y = sc.dequantize_blocks(sb.view(np.float16), zb.view(np.float16), q).view(np.uint16).reshape(-1)
with open(f"{outdir}/frames.hex", "w") as fh:
    for i, w in enumerate(frames):
        tl = 1 if (i % 9 == 8 and (i // 9) % 3 == 2) else 0
        fh.write(f"{tl:01x}{int(w):08x}\n")
with open(f"{outdir}/expected.hex", "w") as fh:
    for i, v in enumerate(y):
        tl = 1 if (i % 64 == 63 and (i // 64) % 3 == 2) else 0
        fh.write(f"{tl:01x}{int(v):04x}\n")
print(f"fp16: {nframes} frames, {len(frames)} words, {len(y)} values")
