# NanoKV-Comp INT4 KV cache: WikiText-2 perplexity

Model Qwen/Qwen2.5-0.5B (24 layers, 2 KV heads, head_dim 64), FP16 weights, GTX 1650 Ti,
ctx 2048, full WikiText-2 test set (299,078 tokens, 146 chunks). Script: `sw/kv_ppl_eval.py`
(selftest: 0 mismatches vs `scale_calculator.py` on 20,000 blocks and all 31,744 FP16 scales).
All K/V tokens are quantised, including the most recent ones (no FP16 residual window).

| Variant | Setting | Ratio | PPL | Loss |
|---|---|---|---|---|
| fp16 | baseline | 1.00x | 13.070 | 0 |
| nanokv | B=32, K per-channel, V per-token (shipped) | 3.56x | 14.294 | +9.36% |
| ktoken | B=32, K per-token too | 3.56x | 51.706 | +295.6% |
| b16 | B=16 | 3.20x | 14.043 | +7.44% |
| b64 | B=64 | 3.76x | 14.692 | +12.41% |
| out1 | B=32 + largest value per block kept in FP16 | 3.10x | 14.037 | +7.40% |

Verdict: the <0.1% target does not hold for symmetric absmax/7 INT4 on this model.
Per-channel K is essential (per-token K is 30x worse). Smaller blocks and an FP16 outlier
each recover only about 2 points.

## Llama 3.2 1B

meta-llama/Llama-3.2-1B (16 layers, 8 KV heads, head_dim 64), same settings (FP16, ctx 2048),
289,077 tokens in 141 chunks. Per-token K (ktoken) was skipped.

| Variant | Ratio | PPL | Loss (Llama 1B) | Loss (Qwen 0.5B) |
|---|---|---|---|---|
| fp16 | 1.00x | 9.751 | 0 | 0 |
| nanokv | 3.56x | 10.280 | +5.42% | +9.36% |
| b16 | 3.20x | 10.143 | +4.02% | +7.44% |
| out1 | 3.10x | 10.118 | +3.76% | +7.40% |
| b64 | 3.76x | 10.454 | +7.21% | +12.41% |

The variants rank the same on both models. None gets near 0.1%.

## Zero-point INT4 and FP16 recent-token window

Same settings (FP16, ctx 2048, full test set). Loss is measured against the FP16 baselines above.
`asym*` = q = round((x - min)/scale) in 0..15, FP16 scale + FP16 min per block (software only, not in RTL yet).
`*_w128` = the newest 128 tokens of each query stay FP16 (KIVI-style residual). The 3.07x ratio is for a 2K
context and rises toward the block ratio as the context grows.

| Variant | Ratio | Qwen 0.5B | Llama 1B |
|---|---|---|---|
| nanokv (shipped, for reference) | 3.56x | +9.36% | +5.42% |
| asym32 | 3.20x | +1.11% | +1.23% |
| asym64 | 3.56x | +1.64% | +2.05% |
| nanokv_w128 | 3.07x | +3.33% | +1.97% |
| asym64_w128 | 3.07x | +0.44% | +0.87% |

Zero-point is the big win: at the same 3.56x, asym64 cuts the loss 4-6x compared with the shipped symmetric scheme.
Zero-point plus the FP16 window gets under 1% on both models. 0.1% is still not reached.

## asym64_w128 in RTL (2026-11-27)

asym64 is now the RTL scheme (rtl/, see DESIGN.md). The 128-token FP16 window stays on the host.
One change in the model: x' = q*scale + min is now rounded to FP16 once, as the hardware does. The runs
above rounded it twice (float64 -> float32 -> float16). The two differ only when |min| is tiny
compared with the result and q*scale sits exactly on an FP16 midpoint. On 19.2M KV-like test values
they agreed bit for bit, so the numbers above should not move. To confirm on the GPU:
`python kv_ppl_eval.py --variants fp16,asym64_w128` (one run per model). `--selftest` now checks
the eval's asym model against sw/scale_calculator.py as well.

## Accuracy push: sink tokens, K-only B=32, Hadamard (2026-11-28)

Same settings (FP16, ctx 2048). Screen = first 40 chunks (81,880 tokens) against an FP16 baseline on the
same chunks (Qwen 12.2291, Llama 9.2930). Full = whole test set against the baselines above.
`sN` = the first N tokens of the sequence stay FP16 for every query (attention sinks; K blocks start at token N).
`k32` = K blocks of 32 tokens, V stays at 64. `had` = 64-point FWHT inside every block before quantising
(inverse after). `hadc` = the same on the block minus its mean (mean stored as an extra FP16).
Ratios are for 2K context; sinks cost N FP16 tokens like the window.

| Variant | Ratio | Qwen screen | Llama screen | Qwen full | Llama full |
|---|---|---|---|---|---|
| asym64_w128 (RTL today) | 3.07x | +0.383% | +0.901% | +0.44% | +0.87% |
| s4_w128 | 3.05x | +0.165% | +0.200% | **+0.167%** | **+0.192%** |
| s16_w128 | 3.01x | +0.137% | +0.192% | | |
| s4_w256 | 2.68x | +0.117% | +0.141% | | |
| k32_w128 | 2.93x | +0.406% | +0.657% | | |
| s4k32_w128 | 2.92x | +0.198% | +0.161% | | |
| had_w128 | 3.07x | +181.4% | +52.8% | | |
| s4had_w128 | 3.05x | +74.7% | +6.45% | | |
| s4k32had_w128 | 2.92x | +7.75% | +1.70% | | |
| s4hadc_w128 | 2.92x | +0.317% | +0.372% | | |

Findings: the first 4 tokens carry huge K/V values (attention sinks) that blow up the range of the first block of
every K channel; keeping them FP16 cuts the loss 2.5x on Qwen and 4.5x on Llama for 0.4% of the ratio.
More sinks (16) or a bigger window (256) help only a little more. K-only B=32 does not help consistently.
An in-block Hadamard hurts: K channels carry large offsets, which the FWHT turns into one huge DC coefficient that
ruins the zero-point quantiser; even mean-centred it is worse than plain zero-point, which already handles the
skew that rotation is meant to remove. The 0.1% target is not reached; s4_w128 is the recommended setting.
