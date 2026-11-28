#!/usr/bin/env python3
"""NanoKV-Comp: perplexity loss of the INT4 KV-cache scheme on a real LLM (WikiText-2).

Every K and V tensor that attention reads is passed through the NanoKV-Comp quantiser
(fake-quant: quantise, then dequantise back to FP16) and perplexity is compared with an
FP16-KV baseline. asym* is bit-exact with sw/scale_calculator.py and the RTL for B = 64; the symmetric
variants with legacy/sym32/sw/scale_calculator.py (the old RTL). Run
`python kv_ppl_eval.py --selftest`  to check both on your machine.

  scale = fp16_rne(absmax / 7), clamped to [2^-14, 9352] (0 if absmax == 0)
  q     = clamp(round_half_even(x / scale), -7, 7)
  x'    = fp16_rne(q * scale)

K is grouped per channel (B consecutive tokens of one channel), V per token (B consecutive
head_dim values of one token). K is quantised after RoPE, which is what an HF/llama.cpp
cache stores and what the FPGA would see.

Quick start (Windows, CPU or CUDA):
  pip install torch transformers datasets accelerate
  python kv_ppl_eval.py --model Qwen/Qwen2.5-0.5B
  huggingface-cli login            # once, after accepting the Llama 3.2 licence on HF
  python kv_ppl_eval.py --model meta-llama/Llama-3.2-1B
  python kv_ppl_eval.py --model meta-llama/Llama-3.2-1B --max-chunks 20   # quicker

Variants (pick with --variants; default: fp16,s4_w128, the locked scheme):
  fp16       baseline: K/V rounded to FP16, nothing else
  nanokv     the shipped design: B=32, K per-channel, V per-token          3.56x
  ktoken     same but K per-token as well (shows why per-channel K matters) 3.56x
  b16        B=16, K per-channel, V per-token                              3.20x
  b64        B=64, K per-channel, V per-token                              3.76x
  out1       B=32, plus the largest |value| of each block kept in FP16
             (16b value + 5b index per block)                              3.10x
  asym32     zero-point INT4: q = round((x-min)/scale) in 0..15, x' = q*scale + min,
             FP16 scale + FP16 min per block, B=32                         3.20x
  asym64     the same with B=64 (same bits/value as nanokv)                3.56x
  nanokv_w128  nanokv + the newest 128 tokens of every query kept in FP16
  asym64_w128  asym64 + the same FP16 window
             (window costs 128 FP16 tokens per head: 3.07x at 2K context,
             approaching 3.56x as the context grows; --ctx sets the eval context)
Windowed variants use their own attention kernel (eval only, no padding): for query t,
keys/values at t-127..t are FP16 and older ones are quantised, which is what a KIVI-style
residual buffer gives at decode time. asym64 (with or without the window) is the scheme in
the RTL; the window itself is kept on the host (see DESIGN.md).

Pass --base-ppl <fp16 ppl> to get loss % when fp16 is not among --variants.
"""
import argparse, json, math, os, sys, time
import torch

MIN_NORMAL = 2.0 ** -14
MAX_SCALE = 9352.0

# ----------------------------------------------------------------------------- quantiser
def _clamp_nonfinite(x16):
    """Inf/NaN -> +/-65504, the same bit rule as the RTL and the numpy golden model."""
    b = x16.contiguous().view(torch.int16)
    bad = (b & 0x7C00) == 0x7C00
    fixed = (b & -0x8000) | 0x7BFF          # -0x8000 == 0x8000 as int16
    return torch.where(bad, fixed, b).view(torch.float16)

def _fp16_rne(v64):
    """float64 -> float16 with a single RNE rounding (torch rounds via float32, so fix
    the rare double-rounding cases by checking the neighbouring fp16 values)."""
    c = v64.to(torch.float32).to(torch.float16)
    cb = c.view(torch.int16).to(torch.int32)
    best, best_err = c, (c.to(torch.float64) - v64).abs()
    for d in (-1, 1):  # values here are >= 0, so +/-1 on the bits = next/prev fp16
        nb = (cb + d).clamp(0, 0x7BFF).to(torch.int16).view(torch.float16)
        err = (nb.to(torch.float64) - v64).abs()
        even = (nb.view(torch.int16) & 1) == 0
        take = (err < best_err) | ((err == best_err) & even & (nb != best))
        best = torch.where(take, nb, best); best_err = torch.where(take, err, best_err)
    return best

def quantize_blocks(x16, outliers=0):
    """x16: float16 [N, B] -> dequantised float16 [N, B] (bit-exact NanoKV-Comp)."""
    x16 = _clamp_nonfinite(x16)
    x = x16.to(torch.float64)
    keep = None
    if outliers:
        idx = x.abs().topk(outliers, dim=1).indices
        keep = torch.zeros_like(x, dtype=torch.bool).scatter_(1, idx, True)
        x = x.masked_fill(keep, 0.0)
    amax = x.abs().amax(dim=1, keepdim=True)
    scale = _fp16_rne(amax / 7.0).to(torch.float64)
    scale = torch.where((amax > 0) & (scale < MIN_NORMAL), torch.full_like(scale, MIN_NORMAL), scale)
    scale = scale.clamp(max=MAX_SCALE)
    q = torch.where(scale > 0, torch.round(x / torch.where(scale > 0, scale, 1.0)), 0.0)  # half-even
    q = q.clamp(-7, 7) + 0.0          # -0 -> +0, as the int8 codes in the RTL
    y = (q.to(torch.float32) * scale.to(torch.float32)).to(torch.float16)   # exact product, 1 RNE
    if keep is not None:
        y = torch.where(keep, x16, y)
    return y

def fwht(x):
    """Orthonormal Walsh-Hadamard transform along the last dim (power of 2): H x / sqrt(n).
    Its own inverse. Adds/subtracts only, plus a power-of-2 scale when n = 4^k (n = 64: /8)."""
    n = x.shape[-1]; y = x.clone(); h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(x.shape)
        h *= 2
    return y / math.sqrt(n)

def _had_wrap(qf, center=False):
    """Rotate each block (64-point FWHT, float32), round to FP16, quantise, dequantise,
    rotate back, round to FP16: what a compressor/decompressor pair with an FWHT stage gives.
    A plain FWHT turns a block's common offset (K channels have large ones) into one huge
    DC coefficient (8x the mean), which wrecks the zero-point quantiser. center=True first
    subtracts the block mean (stored as an extra FP16 per block) so only the residual is rotated."""
    def f(b):
        mu = b.float().mean(dim=1, keepdim=True).to(torch.float16).float() if center else 0.0
        r = fwht(b.float() - mu).to(torch.float16)
        return (fwht(qf(r).float()) + mu).to(torch.float16)
    return f

def fake_quant(t, group, block, outliers=0, asym=False, sinks=0, had=False):
    """t: [..., T, D] (any float dtype) -> same shape/dtype, through FP16 + NanoKV INT4.
    group='token': blocks of `block` head_dim values of one token.
    group='channel': blocks of `block` consecutive tokens of one channel. A trailing
    partial block (T % block tokens) is left in FP16, like a KIVI residual / the
    hardware waiting for a full block."""
    dt = t.dtype
    x = t.to(torch.float16)
    qf = quantize_blocks_asym if asym else (lambda b: quantize_blocks(b, outliers))
    if had:
        qf = _had_wrap(qf, center=(had == "c"))
    if sinks:   # first `sinks` tokens stay FP16; blocks start at token `sinks` (host keeps them)
        y = x.clone()
        if x.shape[-2] > sinks:
            y[..., sinks:, :] = fake_quant(x[..., sinks:, :], group, block, outliers, asym, 0, had)
        return y.to(dt)
    *lead, T, D = x.shape
    if group == "token":
        assert D % block == 0, f"head_dim {D} not a multiple of block {block}"
        y = qf(x.reshape(-1, block)).reshape(x.shape)
    else:
        Tf = (T // block) * block
        y = x.clone()
        if Tf:
            xb = x[..., :Tf, :].reshape(*lead, Tf // block, block, D).transpose(-1, -2)
            yb = qf(xb.reshape(-1, block)).reshape(xb.shape)
            y[..., :Tf, :] = yb.transpose(-1, -2).reshape(*lead, Tf, D)
    return y.to(dt)

def quantize_blocks_asym(x16):
    """Zero-point INT4 (the RTL scheme): x16 float16 [N, B] -> dequantised float16 [N, B].
    min = block minimum (FP16, exact), scale = fp16_rne((max - min) / 15) (raised to 2^-14
    when smaller, 0 when max == min), q = clamp(round_half_even((x - min) / scale), 0, 15),
    x' = fp16_rne(q * scale + min): ONE rounding of the exact value (float64 holds it exactly),
    saturating at +/-65504. Bit-exact with sw/scale_calculator.py and the RTL for B = 64.
    (The first PPL runs rounded x' twice, float64 -> float32 -> float16. That differs from
    one rounding only when |min| is below ~2^-24 of the result and q*scale lands on an FP16
    midpoint; see PPL_RESULTS.md.)"""
    x = _clamp_nonfinite(x16).to(torch.float64) + 0.0          # + 0.0: -0 -> +0
    mn = x.amin(dim=1, keepdim=True); mx = x.amax(dim=1, keepdim=True)
    rng = mx - mn
    scale = _fp16_rne((rng / 15.0).clamp(max=65504.0)).to(torch.float64)
    scale = torch.where((rng > 0) & (scale < MIN_NORMAL), torch.full_like(scale, MIN_NORMAL), scale)
    q = torch.where(scale > 0, torch.round((x - mn) / torch.where(scale > 0, scale, 1.0)), 0.0).clamp(0, 15)
    e = q * scale + mn                                          # exact
    y = _fp16_rne(e.abs())                                      # one RNE rounding, saturating
    return torch.where(e < 0, -y, y)                            # exact 0 stays +0

# name: (K group, V group, block, outliers, asym, fp16 window[, sinks, K block, hadamard])
# sinks: the first N tokens of the sequence stay FP16 for every query (attention sinks);
# K block: overrides the block size for K only; hadamard: 64/32-point FWHT inside every block.
VARIANTS = {
    "fp16":        (None,      None,    0,  0, False, 0),
    "nanokv":      ("channel", "token", 32, 0, False, 0),
    "ktoken":      ("token",   "token", 32, 0, False, 0),
    "b16":         ("channel", "token", 16, 0, False, 0),
    "b64":         ("channel", "token", 64, 0, False, 0),
    "out1":        ("channel", "token", 32, 1, False, 0),
    "asym32":      ("channel", "token", 32, 0, True,  0),
    "asym64":      ("channel", "token", 64, 0, True,  0),
    "nanokv_w128": ("channel", "token", 32, 0, False, 128),
    "asym64_w128": ("channel", "token", 64, 0, True,  128),
    # accuracy push (2026-11-28): options 1 (sinks), 3 (K-only B=32), 4 (Hadamard)
    "s4_w128":       ("channel", "token", 64, 0, True, 128, 4,  64, False),
    "s16_w128":      ("channel", "token", 64, 0, True, 128, 16, 64, False),
    "k32_w128":      ("channel", "token", 64, 0, True, 128, 0,  32, False),
    "had_w128":      ("channel", "token", 64, 0, True, 128, 0,  64, True),
    "s4k32_w128":    ("channel", "token", 64, 0, True, 128, 4,  32, False),
    "s4had_w128":    ("channel", "token", 64, 0, True, 128, 4,  64, True),
    "k32had_w128":   ("channel", "token", 64, 0, True, 128, 0,  32, True),
    "s4k32had_w128": ("channel", "token", 64, 0, True, 128, 4,  32, True),
    "s4hadc_w128":   ("channel", "token", 64, 0, True, 128, 4,  64, "c"),   # mean-centred FWHT
    "s4_w256":       ("channel", "token", 64, 0, True, 256, 4,  64, False),
}

def vcfg(v):
    c = VARIANTS[v]
    kg, vg, b, o, asym, win = c[:6]
    sinks, kb, had = (c[6], c[7], c[8]) if len(c) > 6 else (0, b, False)
    return kg, vg, b, o, asym, win, sinks, kb, had

def ratio(v, ctx=None):
    kg, vg, b, o, asym, win, sinks, kb, had = vcfg(v)
    if kg is None:
        return 1.0
    meta = 16 * (2 if asym else 1) + (16 if had == "c" else 0)
    bk = (4 * kb + meta + o * (16 + math.ceil(math.log2(kb)))) / kb
    bv = (4 * b + meta + o * (16 + math.ceil(math.log2(b)))) / b
    bits = (bk + bv) / 2
    w = min(win + sinks, ctx) if ctx else 0
    if w:
        bits = ((ctx - w) * bits + w * 16) / ctx
    return 16.0 / bits

# ----------------------------------------------------------------------------- HF hook
CURRENT = {"v": "fp16"}

def install_hook():
    from transformers import AttentionInterface
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def nanokv_attention(module, query, key, value, attention_mask, **kw):
        kg, vg, b, o, asym, win, sinks, kb, had = vcfg(CURRENT["v"])
        kf, vf = key.to(torch.float16).to(key.dtype), value.to(torch.float16).to(value.dtype)
        if kg is None:
            return sdpa_attention_forward(module, query, kf, vf, attention_mask, **kw)
        kq = fake_quant(key, kg, kb, o, asym, sinks, had)
        vq = fake_quant(value, vg, b, o, asym, sinks, had)
        if not win:
            return sdpa_attention_forward(module, query, kq, vq, attention_mask, **kw)
        return window_attention(query, kq, vq, kf, vf, win, kw.get("scaling") or query.shape[-1] ** -0.5)

    AttentionInterface.register("nanokv", nanokv_attention)

def window_attention(q, kq, vq, kf, vf, win, scaling, head_chunk=2):
    """Causal attention where query t sees FP16 K/V for keys t-win+1..t and quantised K/V
    for older keys. q [B,Hq,T,D], k/v [B,Hkv,T,D] -> [B,T,Hq,D] like sdpa_attention_forward."""
    B, Hq, T, D = q.shape
    rep = Hq // kq.shape[1]
    tpos = torch.arange(T, device=q.device)
    dist = tpos[:, None] - tpos[None, :]
    causal = dist >= 0
    recent = causal & (dist < win)
    out = torch.empty(B, Hq, T, vf.shape[-1], dtype=q.dtype, device=q.device)
    for h0 in range(0, Hq, head_chunk):
        h1 = min(Hq, h0 + head_chunk)
        kv = slice(h0 // rep, (h1 - 1) // rep + 1)
        def ex(t):   # expand KV heads to the query heads of this chunk
            t = t[:, kv].float().repeat_interleave(rep, dim=1)
            return t[:, h0 - kv.start * rep: h1 - kv.start * rep]
        qq = q[:, h0:h1].float()
        s = torch.where(recent, qq @ ex(kf).transpose(-1, -2), qq @ ex(kq).transpose(-1, -2)) * scaling
        p = s.masked_fill(~causal, float("-inf")).softmax(-1)
        o = (p * recent) @ ex(vf) + (p * (causal & ~recent)) @ ex(vq)
        out[:, h0:h1] = o.to(q.dtype)
        del s, p, o
    return out.transpose(1, 2).contiguous(), None

# ----------------------------------------------------------------------------- perplexity
def load_tokens(tok, cache_dir):
    from datasets import load_dataset
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", cache_dir=cache_dir)
    return tok("\n\n".join(ds["text"]), return_tensors="pt").input_ids[0]

@torch.no_grad()
def perplexity(model, ids, ctx, max_chunks, device):
    n = min(len(ids) // ctx, max_chunks or 10 ** 9)
    nll, cnt = 0.0, 0
    for i in range(n):
        x = ids[i * ctx:(i + 1) * ctx].unsqueeze(0).to(device)
        logits = model(x, use_cache=False).logits.float()
        loss = torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum")
        nll += loss.item(); cnt += ctx - 1
    return math.exp(nll / cnt), n, cnt

# ----------------------------------------------------------------------------- selftest
def selftest(n=20000, seed=7):
    """Compare against sw/scale_calculator.py bit for bit."""
    import numpy as np
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "sc32", os.path.join(here, "..", "legacy", "sym32", "sw", "scale_calculator.py"))
    sc = importlib.util.module_from_spec(spec); spec.loader.exec_module(sc)
    rng = np.random.default_rng(seed); np.seterr(over="ignore")
    x = (rng.normal(0, 1, (n, 32)) * 10 ** rng.uniform(-7, 4.5, (n, 1))).astype(np.float16)
    ties = rng.random(n) < 0.2
    x[ties] = (rng.integers(-13, 14, (ties.sum(), 32)) / 2).astype(np.float16); x[ties, 0] = 7
    x[0, :3] = [np.inf, -np.inf, np.nan]; x[1] = 0
    s, q = sc.quantize_blocks(x)
    ref = sc.dequantize_blocks(s, q).view(np.uint16)
    got = quantize_blocks(torch.from_numpy(x)).numpy().view(np.uint16)
    bad = int((ref != got).sum())
    # also the raw scale rounding, over every fp16 absmax
    a = np.arange(0, 0x7C00, dtype=np.uint16).view(np.float16)
    ref_s = (a.astype(np.float64) / 7).astype(np.float16).view(np.uint16)
    got_s = _fp16_rne(torch.from_numpy(a.astype(np.float64)) / 7).numpy().view(np.uint16)
    bad_s = int((ref_s != got_s).sum())
    print(f"selftest: {n} blocks, {bad} value mismatches; {len(a)} scales, {bad_s} mismatches "
          f"vs legacy/sym32/sw/scale_calculator.py (symmetric B=32)")
    # zero-point INT4, B = 64: the scheme in the RTL (sw/scale_calculator.py)
    import scale_calculator as sc64
    xa = sc64.selftest_blocks(n, rng)
    ref = sc64.roundtrip(xa).view(np.uint16)
    got = quantize_blocks_asym(torch.from_numpy(xa)).numpy().view(np.uint16)
    bad_a = int((ref != got).sum())
    print(f"selftest: {len(xa)} asym64 blocks, {bad_a} value mismatches vs scale_calculator.py (RTL model)")
    return bad == 0 and bad_s == 0 and bad_a == 0

# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    ap.add_argument("--variants", default="fp16,s4_w128")
    ap.add_argument("--base-ppl", type=float, default=None, help="fp16 ppl from an earlier run")
    ap.add_argument("--ctx", type=int, default=2048, help="tokens per chunk (multiple of 64)")
    ap.add_argument("--max-chunks", type=int, default=0, help="0 = whole WikiText-2 test set")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="float16", help="float32/bfloat16/float16 (default float16, as in PPL_RESULTS.md; use float32 on cpu)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--out", default=None, help="write results JSON here")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.threads:
        torch.set_num_threads(a.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = getattr(torch, a.dtype) if a.dtype else (torch.bfloat16 if a.device.startswith("cuda") else torch.float32)
    install_hook()
    tok = AutoTokenizer.from_pretrained(a.model, cache_dir=a.cache_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation="nanokv",
                                                 cache_dir=a.cache_dir).to(a.device).eval()
    ids = load_tokens(tok, a.cache_dir)
    cfg = model.config
    print(f"{a.model}: {cfg.num_hidden_layers} layers, {cfg.num_key_value_heads} KV heads, "
          f"head_dim {getattr(cfg, 'head_dim', None) or cfg.hidden_size // cfg.num_attention_heads}, "
          f"{dtype}, {a.device}; WikiText-2 test = {len(ids)} tokens, ctx {a.ctx}")

    res, base = {}, a.base_ppl
    for v in a.variants.split(","):
        CURRENT["v"] = v
        t0 = time.time()
        ppl, n, cnt = perplexity(model, ids, a.ctx, a.max_chunks, a.device)
        base = ppl if v == "fp16" else base
        d = 100 * (ppl / base - 1) if base else float("nan")
        res[v] = dict(ppl=ppl, delta_pct=d, ratio=ratio(v, a.ctx), chunks=n, tokens=cnt, sec=time.time() - t0)
        if a.out:   # save after every variant (the PC may sleep)
            json.dump(dict(model=a.model, ctx=a.ctx, dtype=str(dtype), results=res), open(a.out, "w"), indent=1)
        print(f"  {v:12s} ppl {ppl:9.4f}   loss {d:+7.3f}%   {ratio(v, a.ctx):.2f}x   ({n} chunks, {time.time()-t0:.0f}s)",
              flush=True)
    if a.out:
        json.dump(dict(model=a.model, ctx=a.ctx, dtype=str(dtype), results=res), open(a.out, "w"), indent=1)

if __name__ == "__main__":
    main()
