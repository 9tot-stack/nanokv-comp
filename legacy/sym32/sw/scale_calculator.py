#!/usr/bin/env python3
"""NanoKV-Comp host tool: dummy KV cache -> scales -> compressed frames.

Golden model for kv_cache_compressor / kv_cache_decompressor. It is bit-exact with the RTL
and with the C++ model in sim/tb_kv_decompressor.cpp.

  scale = fp16_rne(absmax / 7), clamped to [2^-14, 9352] (0 if absmax == 0)
  q     = clamp(round_half_even(x / scale), -7, 7)
  x'    = fp16_rne(q * scale)
Inf/NaN inputs are clamped to +/-65504 before quantisation (like the RTL).

Commands
  gen        write a dummy FP16 KV cache   (layers, 2, kv_heads, tokens, head_dim)
  compress   FP16 file -> frames .bin + metadata .json + decompressed reference
  decompress frames .bin -> FP16 file
  selftest   check the RTL's integer threshold algorithm against this model

Grouping (--k-group / --v-group), one block = 32 values sharing one scale:
  token    32 consecutive head_dim values of one token   (per-token groups)
  channel  32 consecutive tokens of one channel           (per-channel groups)
KIVI-style "--k-group channel --v-group token" is the default. Outlier channels in K
then get their own scale instead of inflating every token's scale.
"""
import argparse, json, sys
import numpy as np

BLOCK = 32
MIN_NORMAL = np.float16(2.0 ** -14)
MAX_SCALE = np.float16(9352.0)          # 0x7091: largest scale with 7*scale <= 65504

# ----------------------------------------------------------------------------- model
def clamp_nonfinite(x16):
    """Inf/NaN -> +/-65504 (bit rule: exponent all ones -> magnitude 0x7BFF)."""
    b = np.ascontiguousarray(x16, dtype=np.float16).view(np.uint16)
    bad = (b & 0x7C00) == 0x7C00
    b = np.where(bad, (b & 0x8000) | 0x7BFF, b).astype(np.uint16)
    return b.view(np.float16)

def quantize_blocks(x16):
    """x16: float16 [N, 32] -> (scale float16 [N], q int8 [N, 32])"""
    x = clamp_nonfinite(x16).astype(np.float64)
    amax = np.abs(x).max(axis=1)
    scale = (amax / 7.0).astype(np.float16)           # float64 -> fp16 is RNE
    scale = np.where((amax > 0) & (scale < MIN_NORMAL), MIN_NORMAL, scale).astype(np.float16)
    scale = np.minimum(scale, MAX_SCALE)
    s64 = scale.astype(np.float64)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(s64 > 0, np.rint(x / s64), 0.0)   # rint = round half to even
    q = np.clip(q, -7, 7).astype(np.int8)
    return scale, q

def dequantize_blocks(scale, q):
    # q * scale is exact in float32 (4b x 11b), so one RNE rounding to fp16
    return (q.astype(np.float32) * scale.astype(np.float32)[:, None]).astype(np.float16)

def pack_frames(scale, q):
    """Blocks -> 9-word frames (little-endian uint32). Odd count padded with a zero block."""
    n = len(scale)
    if n % 2:
        scale = np.append(scale, np.float16(0))
        q = np.vstack([q, np.zeros((1, BLOCK), np.int8)])
    sb = scale.view(np.uint16).astype(np.uint32).reshape(-1, 2)
    nib = (q.astype(np.int16) & 0xF).astype(np.uint32).reshape(-1, 2, 4, 8)  # frame, blk, word, j
    words = (nib << (4 * np.arange(8, dtype=np.uint32))).sum(axis=-1, dtype=np.uint32)
    hdr = (sb[:, 0] | (sb[:, 1] << 16))[:, None]
    return np.hstack([hdr, words.reshape(-1, 8)]).astype("<u4"), n

def unpack_frames(frames, nblocks=None):
    f = frames.reshape(-1, 9).astype(np.uint32)
    scale = np.stack([f[:, 0] & 0xFFFF, f[:, 0] >> 16], axis=1).reshape(-1).astype(np.uint16).view(np.float16)
    nib = (f[:, 1:, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF
    q = nib.astype(np.int8).reshape(-1, BLOCK)
    q = np.where(q > 7, q - 16, q).astype(np.int8)
    if nblocks is not None:
        scale, q = scale[:nblocks], q[:nblocks]
    return scale, q

# ----------------------------------------------------------------------------- layout
def to_blocks(t, group):
    """t: [tokens, head_dim] -> [n, 32] in stream order."""
    T, D = t.shape
    if group == "token":
        assert D % BLOCK == 0, "head_dim must be a multiple of 32 for token groups"
        return t.reshape(T * D // BLOCK, BLOCK)
    assert T % BLOCK == 0, "tokens must be a multiple of 32 for channel groups"
    return t.reshape(T // BLOCK, BLOCK, D).transpose(0, 2, 1).reshape(-1, BLOCK)

def from_blocks(b, group, T, D):
    if group == "token":
        return b.reshape(T, D)
    return b.reshape(T // BLOCK, D, BLOCK).transpose(0, 2, 1).reshape(T, D)

def stats(ref, got):
    r = ref.astype(np.float64); g = got.astype(np.float64)
    err = g - r
    p_sig = np.mean(r * r); p_err = np.mean(err * err)
    return dict(max_abs_err=float(np.abs(err).max()), rmse=float(np.sqrt(p_err)),
                snr_db=float(10 * np.log10(p_sig / p_err)) if p_err > 0 else float("inf"),
                rel_fro=float(np.sqrt(p_err / p_sig)) if p_sig > 0 else 0.0)

# ----------------------------------------------------------------------------- commands
def cmd_gen(a):
    rng = np.random.default_rng(a.seed)
    L, H, T, D = a.layers, a.kv_heads, a.tokens, a.head_dim
    kv = np.empty((L, 2, H, T, D), np.float32)
    for l in range(L):
        for h in range(H):
            # K: per-channel bias + a few large outlier channels (as seen in real LLM keys)
            ch_scale = np.exp(rng.normal(0, 0.5, D)); ch_scale[rng.choice(D, 3, replace=False)] *= 12
            kv[l, 0, h] = rng.normal(0, 1, (T, D)) * ch_scale + rng.normal(0, 0.5, D)
            # V: roughly per-token magnitude variation, no channel outliers
            kv[l, 1, h] = rng.normal(0, 1, (T, D)) * np.exp(rng.normal(0, 0.3, (T, 1)))
    kv.astype(np.float16).tofile(a.out)
    meta = dict(shape=[L, 2, H, T, D], dtype="float16", order="layer,kv,head,token,dim")
    json.dump(meta, open(a.out + ".json", "w"), indent=1)
    print(f"wrote {a.out}: shape {meta['shape']}, {kv.size} values, {kv.size*2} bytes")

def cmd_compress(a):
    meta = json.load(open(a.inp + ".json"))
    L, _, H, T, D = meta["shape"]
    kv = np.fromfile(a.inp, np.float16).reshape(L, 2, H, T, D)
    groups = (a.k_group, a.v_group)
    blocks = [to_blocks(kv[l, k, h], groups[k]) for l in range(L) for k in (0, 1) for h in range(H)]
    blocks = np.vstack(blocks)
    scale, q = quantize_blocks(blocks)
    frames, nblk = pack_frames(scale, q)
    frames.tofile(a.out)
    # decompressed reference, back in the original layout
    deq = dequantize_blocks(scale, q)
    rec = np.empty_like(kv); i = 0
    for l in range(L):
        for k in (0, 1):
            for h in range(H):
                n = T * D // BLOCK
                rec[l, k, h] = from_blocks(deq[i:i + n], groups[k], T, D); i += n
    if a.ref:
        rec.tofile(a.ref)
    raw_b, cmp_b = kv.size * 2, frames.size * 4
    report = dict(shape=meta["shape"], k_group=a.k_group, v_group=a.v_group, blocks=nblk,
                  raw_bytes=raw_b, compressed_bytes=cmp_b, ratio=raw_b / cmp_b,
                  bits_per_value=8 * cmp_b / kv.size,
                  K=stats(kv[:, 0], rec[:, 0]), V=stats(kv[:, 1], rec[:, 1]))
    json.dump(dict(report, stream_order="layer,kv,head,block"), open(a.out + ".json", "w"), indent=1)
    print(f"{a.inp} -> {a.out}: {raw_b} B -> {cmp_b} B, {report['ratio']:.3f}x, "
          f"{report['bits_per_value']:.3f} bit/value")
    for k in ("K", "V"):
        s = report[k]
        print(f"  {k} ({groups[k == 'V']} groups): SNR {s['snr_db']:.2f} dB, "
              f"rel err {100*s['rel_fro']:.2f}%, max |err| {s['max_abs_err']:.4g}")
    if a.hex:   # one 32-bit word per line for $readmemh
        with open(a.hex, "w") as fh:
            fh.writelines(f"{w:08x}\n" for w in frames)

def cmd_decompress(a):
    frames = np.fromfile(a.inp, "<u4")
    scale, q = unpack_frames(frames)
    dequantize_blocks(scale, q).tofile(a.out)
    print(f"{a.inp}: {len(scale)} blocks -> {a.out} (stream order)")

def rtl_quant(x16, s16):
    """The integer threshold algorithm used in kv_cache_compressor.v (scalar)."""
    xb, sb = int(np.float16(x16).view(np.uint16)), int(np.float16(s16).view(np.uint16))
    if (sb & 0x7FFF) == 0:
        return 0
    ex = (xb >> 10) & 31; mx = (xb & 1023) | (1024 if ex else 0); ex = max(ex, 1)
    es = (sb >> 10) & 31; ms = (sb & 1023) | 1024
    d = ex - es + 1
    if d < 0: mag = 0
    elif d > 4: mag = 7
    else:
        v = mx << d
        mag = sum((v >= (2*k+1)*ms) if k % 2 else (v > (2*k+1)*ms) for k in range(7))
    return -mag if xb >> 15 else mag

def cmd_selftest(a):
    rng = np.random.default_rng(a.seed)
    bad = 0
    for _ in range(a.n):
        x = (rng.normal(0, 1, BLOCK) * 10 ** rng.uniform(-6, 4)).astype(np.float16)
        if rng.random() < 0.2:                     # exact ties: scale 1, values k + 0.5
            x = rng.integers(-13, 14, BLOCK).astype(np.float16) / 2; x[0] = 7
        s, q = quantize_blocks(x[None])
        for i in range(BLOCK):
            if rtl_quant(x[i], s[0]) != q[0, i]:
                bad += 1
    print(f"selftest: {a.n} blocks, {bad} mismatches between RTL algorithm and float model")
    sys.exit(1 if bad else 0)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen"); g.add_argument("out")
    g.add_argument("--layers", type=int, default=2); g.add_argument("--kv-heads", type=int, default=8)
    g.add_argument("--tokens", type=int, default=256); g.add_argument("--head-dim", type=int, default=64)
    g.add_argument("--seed", type=int, default=1)
    c = sp.add_parser("compress"); c.add_argument("inp"); c.add_argument("out")
    c.add_argument("--k-group", choices=["token", "channel"], default="channel")
    c.add_argument("--v-group", choices=["token", "channel"], default="token")
    c.add_argument("--ref", help="write decompressed FP16 (original layout)")
    c.add_argument("--hex", help="write frames as $readmemh hex")
    d = sp.add_parser("decompress"); d.add_argument("inp"); d.add_argument("out")
    t = sp.add_parser("selftest"); t.add_argument("-n", type=int, default=3000); t.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    dict(gen=cmd_gen, compress=cmd_compress, decompress=cmd_decompress, selftest=cmd_selftest)[a.cmd](a)

if __name__ == "__main__":
    main()
