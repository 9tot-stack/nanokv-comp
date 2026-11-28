#!/usr/bin/env python3
"""NanoKV-Comp host tool: dummy KV cache -> scales -> compressed frames (asym64_w128).

Golden model for kv_cache_compressor / kv_cache_decompressor. It is bit-exact with the RTL,
with the C++ model in sim/tb_kv_decompressor.cpp and with quantize_blocks_asym() in
sw/kv_ppl_eval.py (the model the perplexity numbers come from).

Block = 64 values, zero-point (asymmetric) INT4, one FP16 scale + one FP16 zero-point:
  x     = clamp Inf/NaN to +/-65504, -0 -> +0
  zp    = min(x)                                   (an FP16 value, stored as is)
  scale = fp16_rne((max(x) - min(x)) / 15)         (0 when max == min,
                                                    raised to 2^-14 when it would be smaller)
  q     = clamp(round_half_even((x - zp) / scale), 0, 15)       (0 when scale == 0)
  x'    = fp16_rne(q * scale + zp)                 one rounding of the exact value,
                                                    +/-65504 on overflow, +0 for an exact 0
One block is one 9-word frame (36 bytes, 4.5 bit/value, 3.56x):
  word 0 = {zp[15:0], scale[15:0]}, words 1..8 = q, value 8k+j in bits [4j+3:4j] of word 1+k.

FP16 attention sinks (the "s4_" part): the first `--sinks` tokens (default 4) stay FP16 on the
host too, in <out>.sink.f16. The 64-token blocks of per-channel K then start at token `sinks`, not 0.
The perplexity tests (sw/PPL_RESULTS.md, variant s4_w128) show this cuts the loss from +0.44% / +0.87%
to +0.17% / +0.19% (Qwen / Llama) for 0.4% of the ratio. `--sinks 0` gives the old asym64_w128 stream.

FP16 recent-token window (the "_w128" part): the newest tokens of every layer/head stay FP16
on the host and never go through the IP. `compress --window 128` keeps between 128 and 191
tokens in FP16 (only full 64-token groups older than the window are compressed, exactly like a
KIVI residual buffer) and writes them to <out>.win.f16 next to the frames.

Commands
  gen        write a dummy FP16 KV cache   (layers, 2, kv_heads, tokens, head_dim)
  compress   FP16 file -> frames .nkv + metadata .json (+ .win.f16 window) + reference
  decompress frames .nkv -> FP16 values in stream order
  selftest   check the RTL algorithms (threshold quantiser, FP adder) against this model

Grouping (--k-group / --v-group), one block = 64 values sharing scale and zero-point:
  token    64 consecutive head_dim values of one token   (per-token groups)
  channel  64 consecutive tokens of one channel           (per-channel groups)
KIVI-style "--k-group channel --v-group token" is the default.
"""
import argparse, json, sys
import numpy as np

BLOCK = 64
FRAME_WORDS = 9
MIN_NORMAL = 2.0 ** -14
QNAN = 0x7E00

# ----------------------------------------------------------------------------- model
def canonical(x16):
    """Inf/NaN -> +/-65504 (exponent all ones -> magnitude 0x7BFF), -0 -> +0."""
    b = np.ascontiguousarray(x16, dtype=np.float16).view(np.uint16)
    b = np.where((b & 0x7C00) == 0x7C00, (b & 0x8000) | 0x7BFF, b)
    b = np.where(b == 0x8000, 0, b).astype(np.uint16)
    return b.view(np.float16)

def quantize_blocks(x16):
    """x16: float16 [N, 64] -> (scale float16 [N], zp float16 [N], q uint8 [N, 64])."""
    xc = canonical(x16)
    x = xc.astype(np.float64)
    zp = xc.min(axis=1)
    mn = x.min(axis=1); rng = x.max(axis=1) - mn          # exact in float64
    scale = (rng / 15.0).astype(np.float16)               # == exact RNE (see DESIGN.md)
    scale = np.where((rng > 0) & (scale < MIN_NORMAL), np.float16(MIN_NORMAL), scale).astype(np.float16)
    s64 = scale.astype(np.float64)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(s64 > 0, np.rint((x - mn[:, None]) / s64), 0.0)   # rint = half to even
    q = np.clip(q, 0, 15).astype(np.uint8)
    return scale, zp, q

def _h2d(b):
    """FP16 bits (uint16 array) -> float64, exact."""
    return np.asarray(b, np.uint16).view(np.float16).astype(np.float64)

def dequantize_blocks(scale, zp, q):
    """Exact value q*scale + zp, one RNE rounding to FP16. Header rules for streams the
    compressor never makes: a zero/subnormal scale counts as 0, an Inf/NaN scale or
    zero-point gives the canonical NaN for the whole block. Overflow saturates to
    +/-65504 and an exact zero is +0."""
    sb = np.asarray(scale, np.float16).view(np.uint16).astype(np.uint32)
    zb = np.asarray(zp, np.float16).view(np.uint16).astype(np.uint32)
    special = (((sb & 0x7C00) == 0x7C00) | ((zb & 0x7C00) == 0x7C00))[:, None]
    sb_eff = np.where((sb & 0x7C00) == 0, 0, sb)
    s = _h2d(np.where(special[:, 0], 0, sb_eff).astype(np.uint16))[:, None]
    z = _h2d(np.where(special[:, 0], 0, zb).astype(np.uint16))[:, None]
    e = q.astype(np.float64) * s + z                       # exact: < 2^18, lsb >= 2^-24
    with np.errstate(over="ignore"):
        y = e.astype(np.float16)                           # numpy: direct, correctly rounded
    yb = y.view(np.uint16)
    yb = np.where((yb & 0x7FFF) == 0x7C00, (yb & 0x8000) | 0x7BFF, yb)   # saturate
    yb = np.where(e == 0, 0, yb)                           # exact zero -> +0
    yb = np.where(special, QNAN, yb).astype(np.uint16)
    return yb.view(np.float16)

def pack_frames(scale, zp, q):
    """Blocks -> 9-word frames (little-endian uint32), one block per frame."""
    sb = np.asarray(scale, np.float16).view(np.uint16).astype(np.uint32)
    zb = np.asarray(zp, np.float16).view(np.uint16).astype(np.uint32)
    nib = q.astype(np.uint32).reshape(-1, 8, 8) & 0xF                     # block, word, j
    words = (nib << (4 * np.arange(8, dtype=np.uint32))).sum(axis=-1, dtype=np.uint32)
    hdr = (sb | (zb << 16))[:, None]
    return np.hstack([hdr, words]).astype("<u4")

def unpack_frames(frames, nblocks=None):
    f = np.asarray(frames).reshape(-1, FRAME_WORDS).astype(np.uint32)
    scale = (f[:, 0] & 0xFFFF).astype(np.uint16).view(np.float16)
    zp = (f[:, 0] >> 16).astype(np.uint16).view(np.float16)
    q = ((f[:, 1:, None] >> (4 * np.arange(8, dtype=np.uint32))) & 0xF).astype(np.uint8).reshape(-1, BLOCK)
    if nblocks is not None:
        scale, zp, q = scale[:nblocks], zp[:nblocks], q[:nblocks]
    return scale, zp, q

def roundtrip(x16):
    """Compress + decompress a [N, 64] block array."""
    return dequantize_blocks(*quantize_blocks(x16))

# ----------------------------------------------------------------------------- RTL algorithms
# Integer mirrors of what the RTL does, vectorised. selftest checks them against the model.

def _key(b):
    """FP16 bits -> unsigned key with the same order as the values (canonical inputs)."""
    b = b.astype(np.int64)
    return np.where(b & 0x8000, 0xFFFF - b, b | 0x8000)

def _fix(b):
    """FP16 bits -> exact signed integer in units of 2^-25 (what fp16 -> fix does)."""
    b = b.astype(np.int64)
    e = (b >> 10) & 31; m = (b & 1023) | np.where(e > 0, 1024, 0)
    v = m << np.maximum(e, 1)
    return np.where(b & 0x8000, -v, v)

def _fix2h(t, mode, xst=None):
    """Signed integer (units 2^-25) -> FP16 bits like nanokv_fix2h.
    mode 0: RNE (xst = extra sticky), 1: ceil (smallest fp16 >= t), 2: smallest fp16 > t.
    Ceil modes saturate to 0x7C00 (= no finite value reaches the threshold)."""
    t = np.asarray(t, np.int64)
    neg = t < 0; a = np.abs(t)
    p = np.where(a > 0, np.floor(np.log2(np.maximum(a, 1))).astype(np.int64), 0)
    p = np.where((a >> p) == 0, p - 1, p); p = np.where((a >> p) > 1, p + 1, p)   # exact msb
    r = np.maximum(p, 11) - 11
    win = a >> r                                           # 12 bits: hidden, frac[9:0], guard
    g = win & 1
    st = (a & ((np.int64(1) << r) - 1)) != 0
    if xst is not None:
        st = st | xst
    mag = (r << 10) + (win >> 1)
    inexact = (g == 1) | st
    if mode == 0:
        res = mag + ((g == 1) & (st | ((mag & 1) == 1)))
    elif mode == 1:
        res = np.where(neg, mag, mag + inexact)
    else:
        res = np.where(neg, mag - ~inexact, mag + 1)
    res = np.where(neg, res, np.minimum(res, 0x7C00))
    return np.where(neg & (res > 0), res | 0x8000, res).astype(np.int64)

def rtl_quantize(x16):
    """The compressor's algorithm: integer scale, then 15 FP16 thresholds per block,
    q = number of thresholds that x reaches (16-bit key compares, no divider per value)."""
    xb = canonical(x16).view(np.uint16).astype(np.int64)
    k = _key(xb)
    kmn = k.min(axis=1); kmx = k.max(axis=1)
    mnb = np.where(kmn & 0x8000, kmn & 0x7FFF, 0xFFFF - kmn)
    mxb = np.where(kmx & 0x8000, kmx & 0x7FFF, 0xFFFF - kmx)
    rng = _fix(mxb) - _fix(mnb)                            # exact, >= 0, < 2^42
    Q, R = rng // 15, rng % 15                             # the divide-by-15 unit
    s = _fix2h(Q, 0, R != 0)
    s = np.where(rng == 0, 0, np.where(Q < 2048, 0x0400, s))  # 2^-14 clamp
    fs2 = _fix(s) >> 1                                     # s/2 in units of 2^-25 (exact)
    T = _fix(mnb)[:, None] + (2 * np.arange(15) + 1)[None, :] * fs2[:, None]
    U = np.stack([_fix2h(T[:, j], 2 if j % 2 == 0 else 1) for j in range(15)], axis=1)
    q = (k[:, :, None] >= _key(U)[:, None, :]).sum(axis=2)
    q = np.where(s[:, None] == 0, 0, q)
    return s.astype(np.uint16), mnb.astype(np.uint16), q.astype(np.uint8)

def rtl_dequant(sb, zb, q):
    """The decompressor's FP adder (normalise P = q*Ms and Z, swap, align with sticky,
    add/sub in a 20-bit window, LZD with subnormal limit, RNE, saturate). Scalar-free
    numpy version of rtl/kv_cache_decompressor.v."""
    sb = np.asarray(sb, np.int64); zb = np.asarray(zb, np.int64); q = np.asarray(q, np.int64)
    es = (sb >> 10) & 31; ez = (zb >> 10) & 31
    special = (es == 31) | (ez == 31)
    ss = (sb >> 15) & 1; sz = (zb >> 15) & 1
    ms = (sb & 1023) | 1024
    P = np.where(es == 0, 0, q * ms)                       # FTZ scale -> P = 0
    msbp = np.where(P >= 16384, 14, np.where(P >= 8192, 13, np.where(P >= 4096, 12, np.where(P >= 2048, 11, 10))))
    lp = 14 - msbp
    Pn = P << lp; EPb = es - lp + 16
    mz = (zb & 1023) | np.where(ez > 0, 1024, 0)
    lz = np.zeros_like(mz)
    for t in range(11):
        lz = np.where((mz > 0) & (mz < (1024 >> t)), t + 1, lz)
    Zn = (mz << lz) << 4; EZb = np.where(mz > 0, np.maximum(ez, 1) - lz + 12, 0)
    zbig = (EZb > EPb) | ((EZb == EPb) & (Zn > Pn))
    A = np.where(zbig, Zn, Pn); B = np.where(zbig, Pn, Zn)
    EA = np.where(zbig, EZb, EPb); EB = np.where(zbig, EPb, EZb)
    sA = np.where(zbig, sz, ss); sub = ss != sz
    d = np.minimum(EA - EB, 31)
    Bw = B << 4
    Bt = (Bw >> d) & ~1                                    # bits >= 1
    stk = (Bw & ((np.int64(1) << d) - 1)) != 0             # everything below what was kept...
    stk = stk | ((Bw >> d) & 1 == 1)                       # ...plus bit 0 itself
    Bt = Bt | stk
    Aw = A << 4
    R = np.where(sub, Aw - Bt, Aw + Bt)                    # >= 0, < 2^20
    lzc = np.zeros_like(R)
    for t in range(20):
        lzc = np.where((R > 0) & (R < (1 << (19 - t))), t + 1, lzc)
    sh = np.minimum(lzc, EA - 12)
    Rn = R << sh
    mag = ((EA - 12 - sh) << 10) + (Rn >> 9)
    g = (Rn >> 8) & 1; st = (Rn & 0xFF) != 0
    mag = mag + (g & (st | (mag & 1)))
    mag = np.minimum(mag, 0x7BFF)
    y = np.where(R == 0, 0, mag | (sA << 15))
    zpass = np.where(zb == 0x8000, 0, zb)                  # P == 0: y = Z (+0 for -0)
    y = np.where(P == 0, zpass, y)
    y = np.where(special, QNAN, y)
    return y.astype(np.uint16)

# ----------------------------------------------------------------------------- layout
def to_blocks(t, group):
    """t: [tokens, head_dim] -> [n, 64] in stream order."""
    T, D = t.shape
    if group == "token":
        assert D % BLOCK == 0, "head_dim must be a multiple of 64 for token groups"
        return t.reshape(T * D // BLOCK, BLOCK)
    assert T % BLOCK == 0, "tokens must be a multiple of 64 for channel groups"
    return t.reshape(T // BLOCK, BLOCK, D).transpose(0, 2, 1).reshape(-1, BLOCK)

def from_blocks(b, group, T, D):
    if group == "token":
        return b.reshape(T, D)
    return b.reshape(T // BLOCK, D, BLOCK).transpose(0, 2, 1).reshape(T, D)

def split_window(T, window, sinks=0):
    """Tokens [0, sinks) stay FP16 (attention sinks), tokens [sinks, sinks + nq) are compressed
    and [sinks + nq, T) stay FP16 (window). nq is a multiple of 64 and at least `window`
    tokens stay FP16 (a KIVI residual buffer flushes 64 tokens at a time). Returns nq."""
    return max(T - sinks - window, 0) // BLOCK * BLOCK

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
    S = a.sinks
    nq = split_window(T, a.window, S)
    if nq == 0:
        sys.exit(f"nothing to compress: {T} tokens, {S} sinks, window {a.window}")
    blocks = np.vstack([to_blocks(kv[l, k, h, S:S + nq], groups[k])
                        for l in range(L) for k in (0, 1) for h in range(H)])
    scale, zp, q = quantize_blocks(blocks)
    frames = pack_frames(scale, zp, q)
    frames.tofile(a.out)
    win = np.ascontiguousarray(kv[:, :, :, S + nq:, :])    # layer, kv, head, token, dim
    sink = np.ascontiguousarray(kv[:, :, :, :S, :])
    if T > S + nq:
        win.tofile(a.out + ".win.f16")
    if S:
        sink.tofile(a.out + ".sink.f16")
    # decompressed reference, back in the original layout
    deq = dequantize_blocks(scale, zp, q)
    rec = kv.copy(); i = 0
    for l in range(L):
        for k in (0, 1):
            for h in range(H):
                n = nq * D // BLOCK
                rec[l, k, h, S:S + nq] = from_blocks(deq[i:i + n], groups[k], nq, D); i += n
    if a.ref:
        rec.tofile(a.ref)
    raw_b, cmp_b, win_b = kv.size * 2, frames.size * 4, (win.size + sink.size) * 2   # window + sinks
    nqv = L * 2 * H * nq * D
    report = dict(shape=meta["shape"], k_group=a.k_group, v_group=a.v_group, block=BLOCK,
                  window=a.window, sinks=S, compressed_tokens=nq, fp16_tokens=T - nq, blocks=len(scale),
                  raw_bytes=raw_b, compressed_bytes=cmp_b, window_bytes=win_b,
                  block_ratio=2 * nqv / cmp_b, ratio=raw_b / (cmp_b + win_b),
                  K=stats(kv[:, 0, :, S:S + nq], rec[:, 0, :, S:S + nq]), V=stats(kv[:, 1, :, S:S + nq], rec[:, 1, :, S:S + nq]))
    json.dump(dict(report, stream_order="layer,kv,head,block",
                   window_order="layer,kv,head,token,dim"), open(a.out + ".json", "w"), indent=1)
    print(f"{a.inp}: tokens {S}..{S+nq-1} compressed, {S} sink + {T-S-nq} newest tokens kept in FP16 (sinks {S}, window {a.window})")
    print(f"  frames  {a.out}: {2*nqv} B -> {cmp_b} B, {report['block_ratio']:.3f}x on the compressed part")
    if T > S + nq:
        print(f"  window  {a.out}.win.f16: {win.size * 2} B FP16")
    if S:
        print(f"  sinks   {a.out}.sink.f16: {sink.size * 2} B FP16")
    print(f"  total   {raw_b} B -> {cmp_b + win_b} B, {report['ratio']:.3f}x "
          f"({8*(cmp_b + win_b)/kv.size:.3f} bit/value)")
    for k in ("K", "V"):
        s = report[k]
        print(f"  {k} ({groups[k == 'V']} groups, compressed part): SNR {s['snr_db']:.2f} dB, "
              f"rel err {100*s['rel_fro']:.2f}%, max |err| {s['max_abs_err']:.4g}")
    if a.hex:   # one 32-bit word per line for $readmemh
        with open(a.hex, "w") as fh:
            fh.writelines(f"{w:08x}\n" for w in frames.reshape(-1))

def cmd_decompress(a):
    frames = np.fromfile(a.inp, "<u4")
    scale, zp, q = unpack_frames(frames)
    dequantize_blocks(scale, zp, q).tofile(a.out)
    print(f"{a.inp}: {len(scale)} blocks -> {a.out} (stream order)")

def selftest_blocks(n, rng):
    """Random FP16 blocks covering KV-like data, narrow ranges far from 0, ties, raw bit
    patterns, subnormals, zeros, Inf/NaN and the +/-65504 corners."""
    out = []
    m = n // 6
    out.append((rng.normal(0, 1, (m, BLOCK)) * 10 ** rng.uniform(-7, 4.5, (m, 1))))
    c = rng.uniform(-6e4, 6e4, (m, 1))
    out.append(c + rng.normal(0, 1, (m, BLOCK)) * np.abs(c) * 10 ** rng.uniform(-4, -0.5, (m, 1)))
    t = rng.integers(0, 31, (m, BLOCK)) / 2.0 * 2.0 ** rng.integers(-10, 8, (m, 1)); t[:, 0] = 0; t[:, 1] = 15 * 2.0 ** -3
    out.append(t + rng.integers(-3, 3, (m, 1)))
    with np.errstate(over="ignore"):
        out = [np.clip(o, -65504, 65504).astype(np.float16) for o in out]
    b = (rng.integers(0, 0x10000, (m, BLOCK))).astype(np.uint16); out.append(b.view(np.float16))
    cb = rng.integers(0, 0x7C00, (m, 1)); b = np.clip(cb + rng.integers(-40, 40, (m, BLOCK)), 0, 0x7BFF)
    b = (b | (rng.integers(0, 2, (m, 1)) << 15)).astype(np.uint16); out.append(b.view(np.float16))
    b = rng.integers(0, 0x0800, (m, BLOCK)) | (rng.integers(0, 2, (m, BLOCK)) << 15)
    out.append(b.astype(np.uint16).view(np.float16))
    x = np.vstack(out)
    x[0] = 0; x[1, :] = -0.0; x[2, ::2] = 65504; x[2, 1::2] = -65504; x[3, :] = 65504; x[3, 5] = 65472
    x[4, :3] = [np.inf, -np.inf, np.nan]
    x[5] = np.array([2 ** -24, 15.046875, 3.0] + [1.0] * 61, np.float16)   # double-rounding case
    return x

def cmd_selftest(a):
    rng = np.random.default_rng(a.seed)
    x = selftest_blocks(a.n, rng)
    s, z, q = quantize_blocks(x)
    s2, z2, q2 = rtl_quantize(x)
    bad_s = int((s.view(np.uint16) != s2).sum()); bad_z = int((z.view(np.uint16) != z2).sum())
    bad_q = int((q != q2).sum())
    print(f"compressor : {len(x)} blocks; scale {bad_s}, zero-point {bad_z}, q {bad_q} mismatches "
          f"(RTL algorithm vs model)")
    # decompressor: compressor headers and arbitrary header bit patterns, all 16 codes
    n2 = a.n * 4
    sb = rng.integers(0, 0x10000, n2).astype(np.uint16); zb = rng.integers(0, 0x10000, n2).astype(np.uint16)
    sb[: n2 // 4] &= 0x7FFF                                # compressor-like: positive scales
    sb[n2 // 4: n2 // 2] = (sb[n2 // 4: n2 // 2] & 0x3FF) | (rng.integers(1, 3, n2 // 4) << 10)  # tiny
    zb[n2 // 2: 3 * n2 // 4] = zb[n2 // 2: 3 * n2 // 4] & 0x83FF                               # subnormal zp
    sb = np.concatenate([sb, s.view(np.uint16)]); zb = np.concatenate([zb, z.view(np.uint16)])
    qq = np.concatenate([rng.integers(0, 16, (n2, BLOCK)), q]).astype(np.uint8)
    ref = dequantize_blocks(sb.view(np.float16), zb.view(np.float16), qq).view(np.uint16)
    got = rtl_dequant(sb[:, None], zb[:, None], qq)
    bad_d = int((ref != got).sum())
    print(f"decompressor: {ref.size} values; {bad_d} mismatches (RTL FP adder vs model)")
    ok = bad_s == bad_z == bad_q == bad_d == 0
    print("selftest PASSED" if ok else "selftest FAILED")
    sys.exit(0 if ok else 1)

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("gen"); g.add_argument("out")
    g.add_argument("--layers", type=int, default=2); g.add_argument("--kv-heads", type=int, default=8)
    g.add_argument("--tokens", type=int, default=512); g.add_argument("--head-dim", type=int, default=64)
    g.add_argument("--seed", type=int, default=1)
    c = sp.add_parser("compress"); c.add_argument("inp"); c.add_argument("out")
    c.add_argument("--k-group", choices=["token", "channel"], default="channel")
    c.add_argument("--v-group", choices=["token", "channel"], default="token")
    c.add_argument("--window", type=int, default=128, help="newest tokens kept in FP16 (0 = none)")
    c.add_argument("--sinks", type=int, default=4, help="first tokens kept in FP16, blocks start after them (0 = none)")
    c.add_argument("--ref", help="write the reconstructed cache (original layout, window included)")
    c.add_argument("--hex", help="write frames as $readmemh hex")
    d = sp.add_parser("decompress"); d.add_argument("inp"); d.add_argument("out")
    t = sp.add_parser("selftest"); t.add_argument("-n", type=int, default=6000); t.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    dict(gen=cmd_gen, compress=cmd_compress, decompress=cmd_decompress, selftest=cmd_selftest)[a.cmd](a)

if __name__ == "__main__":
    main()
