# Applies the attention-sink change to sw/scale_calculator.py, sw/nanokv_uart.py, README.md, DESIGN.md.
# Run from the repo root (nanokv-comp). Every replacement must match exactly once, else it stops without writing that file.
import sys
def edit(p, pairs):
    s = open(p, newline="").read()
    crlf = "\r\n" in s
    s = s.replace("\r\n", "\n")
    for a, b in pairs:
        if s.count(a) != 1:
            sys.exit(f"{p}: snippet not found exactly once: {a[:70]!r}")
        s = s.replace(a, b)
    open(p, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print("patched", p)
edit("sw/scale_calculator.py", [
('''FP16 recent-token window (the "_w128" part):''','''FP16 attention sinks (the "s4_" part): the first `--sinks` tokens (default 4) stay FP16 on the
host too, in <out>.sink.f16. The 64-token blocks of per-channel K then start at token `sinks`, not 0.
The perplexity tests (sw/PPL_RESULTS.md, variant s4_w128) show this cuts the loss from +0.44% / +0.87%
to +0.17% / +0.19% (Qwen / Llama) for 0.4% of the ratio. `--sinks 0` gives the old asym64_w128 stream.

FP16 recent-token window (the "_w128" part):'''),
('''def split_window(T, window):
    """Tokens [0, nq) are compressed, [nq, T) stay FP16: nq is a multiple of 64 and at
    least `window` tokens stay FP16 (a KIVI residual buffer flushes 64 tokens at a time)."""
    return max(T - window, 0) // BLOCK * BLOCK''','''def split_window(T, window, sinks=0):
    """Tokens [0, sinks) stay FP16 (attention sinks), tokens [sinks, sinks + nq) are compressed
    and [sinks + nq, T) stay FP16 (window). nq is a multiple of 64 and at least `window`
    tokens stay FP16 (a KIVI residual buffer flushes 64 tokens at a time). Returns nq."""
    return max(T - sinks - window, 0) // BLOCK * BLOCK'''),
('''    nq = split_window(T, a.window)
    if nq == 0:
        sys.exit(f"nothing to compress: {T} tokens, window {a.window}")
    blocks = np.vstack([to_blocks(kv[l, k, h, :nq], groups[k])''','''    S = a.sinks
    nq = split_window(T, a.window, S)
    if nq == 0:
        sys.exit(f"nothing to compress: {T} tokens, {S} sinks, window {a.window}")
    blocks = np.vstack([to_blocks(kv[l, k, h, S:S + nq], groups[k])'''),
('''    win = np.ascontiguousarray(kv[:, :, :, nq:, :])        # layer, kv, head, token, dim
    if T > nq:
        win.tofile(a.out + ".win.f16")''','''    win = np.ascontiguousarray(kv[:, :, :, S + nq:, :])    # layer, kv, head, token, dim
    sink = np.ascontiguousarray(kv[:, :, :, :S, :])
    if T > S + nq:
        win.tofile(a.out + ".win.f16")
    if S:
        sink.tofile(a.out + ".sink.f16")'''),
('''                rec[l, k, h, :nq] = from_blocks''','''                rec[l, k, h, S:S + nq] = from_blocks'''),
('''    raw_b, cmp_b, win_b = kv.size * 2, frames.size * 4, win.size * 2''','''    raw_b, cmp_b, win_b = kv.size * 2, frames.size * 4, (win.size + sink.size) * 2   # window + sinks'''),
('''window=a.window, compressed_tokens=nq, fp16_tokens=T - nq, blocks''','''window=a.window, sinks=S, compressed_tokens=nq, fp16_tokens=T - nq, blocks'''),
('''K=stats(kv[:, 0, :, :nq], rec[:, 0, :, :nq]), V=stats(kv[:, 1, :, :nq], rec[:, 1, :, :nq]))''','''K=stats(kv[:, 0, :, S:S + nq], rec[:, 0, :, S:S + nq]), V=stats(kv[:, 1, :, S:S + nq], rec[:, 1, :, S:S + nq]))'''),
('''tokens 0..{nq-1} compressed, {T-nq} newest tokens kept in FP16 (window {a.window})")''','''tokens {S}..{S+nq-1} compressed, {S} sink + {T-S-nq} newest tokens kept in FP16 (sinks {S}, window {a.window})")'''),
('''    if T > nq:
        print(f"  window  {a.out}.win.f16: {win_b} B FP16")''','''    if T > S + nq:
        print(f"  window  {a.out}.win.f16: {win.size * 2} B FP16")
    if S:
        print(f"  sinks   {a.out}.sink.f16: {sink.size * 2} B FP16")'''),
('''    c.add_argument("--window", type=int, default=128, help="newest tokens kept in FP16 (0 = none)")''','''    c.add_argument("--window", type=int, default=128, help="newest tokens kept in FP16 (0 = none)")
    c.add_argument("--sinks", type=int, default=4, help="first tokens kept in FP16, blocks start after them (0 = none)")'''),
])
edit("sw/nanokv_uart.py", [
('''(<nkv>.win.f16, which stays on the host and never goes to the board)''','''(<nkv>.win.f16) and the attention sinks (<nkv>.sink.f16), which stay on the host
              and never go to the board'''),
('''    L, _, H, T, D = meta["shape"]; nq = meta["compressed_tokens"]''','''    L, _, H, T, D = meta["shape"]; nq = meta["compressed_tokens"]
    S = meta.get("sinks", 0)                      # first S tokens are FP16 sinks; blocks start at token S'''),
('''    if T > nq:
        kv[:, :, :, nq:, :] = np.fromfile(nkv + ".win.f16", np.float16).reshape(L, 2, H, T - nq, D)''','''    if S:
        kv[:, :, :, :S, :] = np.fromfile(nkv + ".sink.f16", np.float16).reshape(L, 2, H, S, D)
    if T > S + nq:
        kv[:, :, :, S + nq:, :] = np.fromfile(nkv + ".win.f16", np.float16).reshape(L, 2, H, T - S - nq, D)'''),
('''                kv[l, k, h, :nq] = sc.from_blocks''','''                kv[l, k, h, S:S + nq] = sc.from_blocks'''),
('''({nq} from the board, {T - nq} FP16 window)''','''({nq} from the board, {S} FP16 sinks, {T - S - nq} FP16 window)'''),
])
edit("README.md", [
('''The newest 128 tokens stay
in FP16 on the host (scheme `asym64_w128`, chosen from the perplexity tests in `sw/PPL_RESULTS.md`:
+0.44% PPL on Qwen2.5-0.5B, +0.87% on Llama 3.2 1B, 3.07x at 2K context).''','''The first 4 tokens (attention sinks)
and the newest 128 tokens stay in FP16 on the host (scheme `s4_w128`, chosen from the perplexity tests in
`sw/PPL_RESULTS.md`: +0.17% PPL on Qwen2.5-0.5B, +0.19% on Llama 3.2 1B, 3.05x at 2K context; without the
sinks, `asym64_w128`, it was +0.44% / +0.87%).'''),
('''`scale_calculator.py compress --window 128` (the default) keeps them in `<out>.win.f16`, and
`nanokv_uart.py decompress --rebuild` puts the cache back together.''','''`scale_calculator.py compress --window 128` (the default) keeps them in `<out>.win.f16`. The same goes for
the first 4 tokens, `--sinks 4` (the default), which go to `<out>.sink.f16`; the 64-token blocks then start at
token 4. `nanokv_uart.py decompress --rebuild` puts the cache back together. The RTL is unchanged.'''),
('''#   tokens 0..383 compressed (1572864 B -> 442368 B, 3.556x), 128 newest tokens FP16 in kv.nkv.win.f16;
#   total 2.169x at this short context; prints SNR / relative error for K and V''','''#   tokens 4..387 compressed (1572864 B -> 442368 B, 3.556x), 4 sink tokens FP16 in kv.nkv.sink.f16,
#   129 newest tokens FP16 in kv.nkv.win.f16; total about 2.15x at this short context;
#   prints SNR / relative error for K and V'''),
('''#   --rebuild merges the board output with the FP16 window: kv_board_full.f16 == kv_rec.f16''','''#   --rebuild merges the board output with the FP16 sinks and window: kv_board_full.f16 == kv_rec.f16'''),
('''Use `--window 0` to compress every token, as the old flow did.''','''Use `--sinks 0 --window 0` to compress every token, as the old flow did (`--sinks 0` alone gives `asym64_w128`).'''),
('''and differ only on contrived blocks (DESIGN.md 2.1). To confirm the published asym64_w128 numbers on your GPU:''','''and differ only on contrived blocks (DESIGN.md 2.1). To confirm the published s4_w128 numbers on your GPU
(`--dtype float16` is needed to match them):'''),
('''python kv_ppl_eval.py --model Qwen/Qwen2.5-0.5B --variants fp16,asym64_w128
python kv_ppl_eval.py --model meta-llama/Llama-3.2-1B --variants fp16,asym64_w128''','''python kv_ppl_eval.py --model Qwen/Qwen2.5-0.5B --dtype float16 --variants fp16,s4_w128
python kv_ppl_eval.py --model meta-llama/Llama-3.2-1B --dtype float16 --variants fp16,s4_w128'''),
('''* The perplexity loss is under 1% on the two models tested, not 0.1%.''','''* The perplexity loss is about 0.2% on the two models tested (s4_w128), not 0.1%. 4 sinks + a 256 window
  gets +0.12% / +0.14% on a 40-chunk screen but costs ratio (2.68x at 2K). In-block Hadamard rotation and
  K-only 32-value blocks were tried and do not help (PPL_RESULTS.md).'''),
])
edit("DESIGN.md", [
('''(`sw/PPL_RESULTS.md`, variant `asym64_w128`:
+0.44% on Qwen2.5-0.5B, +0.87% on Llama 3.2 1B at 2K context).''','''(`sw/PPL_RESULTS.md`, variant `asym64_w128`:
+0.44% on Qwen2.5-0.5B, +0.87% on Llama 3.2 1B at 2K context), plus 4 FP16 attention-sink tokens kept on the
host (`s4_w128`: +0.17% / +0.19%, 3.05x). The sinks need no RTL change.'''),
('''| Newest 128 tokens kept in FP16 | **Host** (`scale_calculator.py --window`, `nanokv_uart.py --rebuild`) | See below |''','''| Newest 128 tokens kept in FP16 | **Host** (`scale_calculator.py --window`, `nanokv_uart.py --rebuild`) | See below |
| First 4 tokens (attention sinks) kept in FP16 | **Host** (`--sinks`, default 4) | Same reasons as the window; the per-channel K blocks start at token 4 |'''),
('''- `nanokv_uart.py decompress ... --rebuild full.f16` merges the board output and the window back into''','''- `compress --sinks 4` (the default) keeps tokens 0..3 in FP16 in `<out>.sink.f16` and starts the 64-token
  blocks at token 4. The frame format and the RTL do not change; only which tokens the host sends.
- `nanokv_uart.py decompress ... --rebuild full.f16` merges the board output, the sinks and the window back into'''),
])
