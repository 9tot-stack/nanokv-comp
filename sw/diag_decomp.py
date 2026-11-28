#!/usr/bin/env python3
"""Explain a decompress-mode mismatch on the board.
  py diag_decomp.py kv.nkv kv_board.f16
Prints the first frame expected vs received and tests common explanations."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale_calculator as sc

nkv, got_f = sys.argv[1], sys.argv[2]
w = np.fromfile(nkv, "<u4")
s, z, q = sc.unpack_frames(w)
exp = sc.dequantize_blocks(s, z, q).view(np.uint16).reshape(-1)
got = np.fromfile(got_f, np.uint16)
n = min(len(exp), len(got)); exp, got = exp[:n], got[:n]
print(f"values compared: {n}; equal: {100*(exp == got).mean():.2f}%")
sb, zb = s.view(np.uint16), z.view(np.uint16)
for f in range(2):
    print(f"frame {f}: header {w[f*9]:08x} (scale {sb[f]:04x}, zp {zb[f]:04x})  q[0:16] {list(q[f][:16])}")
    print("  expected:", " ".join(f"{v:04x}" for v in exp[f*64:f*64+16]))
    print("  received:", " ".join(f"{v:04x}" for v in got[f*64:f*64+16]))
g = got.reshape(-1, 64)[: len(sb)]; e = exp.reshape(-1, 64)[: len(sb)]
vals, cnt = np.unique(got, return_counts=True)
top = sorted(zip(cnt, vals), reverse=True)[:5]
print("most common received values:", ", ".join(f"{v:04x} x{c}" for c, v in top))
tests = {
    "every value = the block zero-point": np.repeat(zb, 64),
    "every value = the block scale": np.repeat(sb, 64),
    "q*scale only (zero-point ignored)": sc.dequantize_blocks(s, np.zeros_like(z), q).view(np.uint16).reshape(-1),
    "zero-point/scale swapped in the header": sc.dequantize_blocks(z, s, q).view(np.uint16).reshape(-1),
}
try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "legacy", "sym32", "sw"))
    import importlib; old = importlib.import_module("scale_calculator")
except Exception:
    old = None
for name, t in tests.items():
    t = t[:n]
    print(f"  {100*(t == got).mean():6.2f}% match: {name}")
for k in (1, -1, 2, -2, 64, -64):
    a = np.roll(exp, k)
    print(f"  {100*(a == got).mean():6.2f}% match: expected shifted by {k} values")
nan = (got == 0x7E00).mean()
print(f"  {100*nan:6.2f}% of received values are 0x7E00 (NaN)")
print(f"  {100*((got & 0x7FFF) == 0x7BFF).mean():6.2f}% are +/-65504; {100*(got == 0).mean():6.2f}% are 0")
