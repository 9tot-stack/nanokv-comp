# NanoKV-Comp design: s4_w128 (asym64 zero-point INT4 in RTL + 4 FP16 sinks and a 128-token FP16 window on the host)

The locked scheme is `s4_w128`, the winner of the perplexity tests (`sw/PPL_RESULTS.md`): +0.167% on Qwen2.5-0.5B and
+0.192% on Llama 3.2 1B over the full WikiText-2 test set at 2K context, 3.05x. The RTL implements the asym64 block
format; the first 4 tokens (attention sinks) and the newest 128 tokens stay FP16 on the host. Without the sinks
(`asym64_w128`) the loss was +0.44% / +0.87%. The sinks need no RTL change. The symmetric 32-value RTL that
ran on the board before is kept in `legacy/sym32/` for reference.

Status (all from `sim/Makefile`, Yosys 0.33, Verilator 5.020, Icarus 12):

- Both cores lint clean (Verilator `-Wall`).
- 288 million values went compressor -> decompressor in Verilator with random stalls on both ends,
  with 0 mismatches against the C++ model. A Python file -> RTL run gave byte-identical output (`cmp`).
- The decompressor on its own: 1M values with arbitrary header bit patterns, 0 errors, 1.000 value/clk.
- The UART-level sim of `nanokv_top` passes in decompress, compress and echo; `make bench` checks bench mode.
- The decompressor synthesizes to about 890 LUT + 249 ALU (budget 3,000). The whole top routes at
  45 MHz in nextpnr-gowin (target 27 MHz).
- **On the real Tang Nano 9K (built with Gowin EDA): bit-exact in both directions over UART.**
  Decompress of a 442 KB asym64 file (1.57 MB out) and compress of 200 frames both gave 0 mismatching bytes,
  and `--rebuild` reproduced the full cache. With s4_w128 (512-token file, 4 sinks) decompress + `--rebuild` gave
  0 mismatching bytes, 1.816x, and a file byte-identical to `compress --ref` (`results/decompress.txt`);
  compress of 200 frames gave 0 mismatching bytes (`results/compress.txt`).
- **Bench mode on the board** (`nanokv_uart.py bench --units 256`, 16,777,216 values per core, `results/bench.txt`):
  compressor 16,777,341 clocks and decompressor 16,777,236 clocks, both 1.0000 values/clk, 27.00 Mvalues/s,
  54.0 MB/s FP16, compressor input never held off, checksums match the model, PASS.
- **Gowin EDA place & route** (V1.9.11.03, `results/nanokvCache.rpt.html`), whole top: logic 3,379 / 8,640 (40%;
  2,271 LUT + 1,054 ALU + 9 RAM16), registers 3,002 / 6,693 (45%), CLS 2,734 / 4,320 (64%), BSRAM 2 SDPB (8%).
  Gowin timing (`results/nanokvCache_tr_content.html`): Fmax 38.094 MHz against 27 MHz, worst setup slack +10.786 ns,
  worst hold slack +0.565 ns, 0 violated endpoints.
- Board bring-up lesson: the first Gowin build of the decompressor gave wrong output while Yosys's
  netlist of the same RTL passed simulation. It worked after the two header words became plain registers
  (instead of an inferred memory) and each pipeline flag got its own register (instead of bits of one
  vector driven from several always blocks). `sw/hw_probe.py` sends hand-made frames to the board for a quick check.

## 1. What is in the IP and what is not

| Part of s4_w128 | Where | Why |
|---|---|---|
| Zero-point INT4, 64-value blocks, FP16 scale + FP16 zero-point | **RTL** (both cores) | This is the data path that moves bytes |
| Newest 128 tokens kept in FP16 | **Host** (`scale_calculator.py --window`, `nanokv_uart.py --rebuild`) | See below |
| First 4 tokens (attention sinks) kept in FP16 | **Host** (`--sinks`, default 4) | Same reasons as the window; the per-channel K blocks start at token 4 |

**Why the FP16 window is not in the IP:**

1. **The window is the accumulation buffer.** A per-channel K block is 64 consecutive tokens of
   one channel, so it cannot be compressed until 64 tokens exist. A KIVI-style cache keeps the
   newest tokens in FP16 anyway, then flushes the oldest 64 to the compressor once the residual
   reaches 128 + 64. The `_w128` window is that same buffer. Only the cache manager (host, NPU
   driver, DMA descriptors) knows the decode position and when a group is complete. The IP
   would only see a stream of blocks.
2. **Passthrough would only copy bytes.** FP16 window tokens need no transformation. A passthrough
   frame type would need a tag in the header, a second output rate (16 values per frame instead of 64),
   and an escape value that compressed data can never produce. That costs LUTs and test
   effort, and the memory system already does the job with a plain copy.
3. **On this board the window does not fit anywhere useful.** The UART host holds it. On a real
   system it is 128 tokens x head_dim x 2 B per layer-head for each of K and V (32 KB for K+V at head_dim 64), which
   is NPU SRAM or a separate DMA region.

If a future system can only read KV through the decompressor, a raw-frame mode is cheap to add:
a header with scale = 0x7C00 (Inf, never produced by the compressor) could mean "16 raw FP16
words follow". I have not built it.

On the host side the window works like this:

- `compress --window 128` compresses only full 64-token groups older than the window. It keeps
  between 128 and 191 newest tokens in FP16 in `<out>.win.f16`.
- `compress --sinks 4` (the default) keeps tokens 0..3 in FP16 in `<out>.sink.f16` and starts the 64-token
  blocks at token 4. The frame format and the RTL do not change; only which tokens the host sends.
- `nanokv_uart.py decompress ... --rebuild full.f16` merges the board output, the sinks and the window back into
  the original layout. It also prints the real ratio.

## 2. Data format

One **block** = 64 UINT4 values + FP16 scale + FP16 zero-point = 36 bytes = exactly one
**frame** of 9 x 32-bit words (4.5 bits/value, 3.56x, the same as the old format):

| Word | Bits 31..16 | Bits 15..0 |
|------|-------------|------------|
| 0    | zp (FP16)   | scale (FP16) |
| 1-8  | q values 8(k-1)+7 .. 8(k-1) in nibbles 7..0 of word k |  |

Value `8k+j` sits in bits `[4j+3:4j]` of word `1+k`, unsigned 0..15. The stream is
little-endian, so byte `i/2` of the data holds value `i` in its low nibble when `i` is even.
`s_axis_tlast` is optional. If used, it must be on word 8 and comes out on value 63.

**Quantization (compressor, bit-exact with `quantize_blocks()` in `sw/scale_calculator.py`):**

```
x     : Inf/NaN -> +/-65504, -0 -> +0
zp    = min(x)                                        an FP16 value, stored as is
scale = fp16_rne((max(x) - min(x)) / 15)             0 if max == min; 2^-14 if smaller than that
q     = clamp(round_half_even((x - zp) / scale), 0, 15)    0 if scale == 0
```

**Dequantization (decompressor, bit-exact with `dequantize_blocks()`):**

```
y = fp16_rne(q * scale + zp)        exact sum, ONE rounding (nearest even)
    overflow -> +/-65504 (saturate), exact zero -> +0
    q == 0, or a zero/subnormal scale (flushed to 0): y = zp (-0 -> +0)
    Inf/NaN scale or zero-point: 0x7E00 (qNaN) for the whole block
```

The rules on the last two lines only matter for streams the compressor never makes. The scale clamp
means the compressor never writes a subnormal scale. The largest scale is 8736 (range 131008 / 15).

### 2.1 One rounding instead of two (a change to the eval model)

The first PPL runs computed `x' = (q*scale + min)` in float64, then `.to(float32).to(float16)`.
That rounds twice. It differs from one correct rounding when the exact sum has more than 24
significant bits and q*scale lands exactly on an FP16 midpoint. That only happens when |zp| is
tiny compared with the result. Example: zp = 2^-24, scale = 1.0029296875, q = 3. The exact value is
3.00878906... + 2^-24, which rounds to 3.0098 once and to 3.0078 through float32.

An exact single rounding is what the hardware can do, so the eval model now does that too
(`quantize_blocks_asym()` in `kv_ppl_eval.py`, which also saturates instead of returning Inf).
On 19.2M KV-like test values the old and new models agree bit for bit. They differ only on
adversarial bit patterns. The published asym64_w128 numbers therefore stand. Re-run
`python kv_ppl_eval.py --variants asym64_w128 --base-ppl <fp16>` to confirm on your GPU.

`--selftest` now also checks the eval's asym model against `scale_calculator.py` (0 mismatches).

### 2.2 Why the float64 model is exact

All values are multiples of 2^-24 below 2^17, so `max - min`, `x - zp` and `q*scale + zp` are
exact in float64. `(max-min)/15` rounded to float64 and then to FP16 gives the correctly
rounded FP16, because 1/15 never terminates in binary, so no float64 quotient lands on an FP16
midpoint. The same argument covers `rint((x - zp)/scale)`: a float64 quotient never lands
on k + 1/2 unless the exact one does. numpy's float64 -> float16 conversion rounds once.

## 3. Decompressor (`rtl/kv_cache_decompressor.v`)

```
 32-bit AXI-Stream in ─► FRAME WRITER (word 0 -> header reg, words 1..8 -> BSRAM, 2-slot ping-pong)
                                  │
 READ SEQUENCER idx 0..63 ────────┤  one stall enable for the whole pipe: adv = !m_tvalid | m_tready
                                  ▼
 S1 BSRAM word, header            S7  align B: >> d into a 19-bit window, bit 0 = sticky
 S2 nibble q, decode S, normalise Z   S8  R = A +/- B (20 bits, R >= 0 because |A| >= |B|)
 S3 partial products q[1:0]*M, q[3:2]*M   S9  leading-zero count
 S4 P = q * Ms (15 bits)          S10 shift left by min(lzc, limit): subnormal results come out right
 S5 normalise P (MSB at bit 14)   S11 round to nearest even, saturate, NaN/bypass mux -> 16-bit out
 S6 swap so |A| >= |B|, d = EA - EB
```

The adder is a classic guard/round/sticky FP adder, sized for this one case:

- **Operands.** P = q x Ms is exact in 15 bits. Z has 11 bits. Both are normalized to MSB = bit 14.
  Z is normalized once per block, so subnormal zero-points work.
- **Window.** A sits at bits 18..4, and B is shifted right by d.
  - When d <= 3, nothing is lost and the sum is exact, even with full cancellation.
  - When d >= 4, the bits below bit 1 are ORed into bit 0. |B| < |A|/8 there, so R > 7/8 |A| and
    the result shifts left by at most one place. The guard bit stays at bit 7 or above, and the
    sticky bit is correct for both add and subtract.
- **Normalization.** The left shift is capped so the exponent cannot go below 1. A result below
  2^-14 is then a correctly placed subnormal, and the same RNE step rounds it.
- **Zero product.** P == 0 (q = 0 or a flushed scale) bypasses the adder and outputs zp.

Throughput is 1 value/clk. The latency is 9 input beats to fill a slot, then 11 clocks.

## 4. Compressor (`rtl/kv_cache_compressor.v`)

```
 FILL   ─► data slot (BSRAM, 4 slots x 32 words) + running min/max of 16-bit order keys
   │  {mn, mx}
 ENGINE (once per block, ~53 clocks, one shared datapath)
   fp16 -> fixed (signed, units 2^-25, 43 bits: every FP16 is exact)
   range = mx - mn  ─►  / 15 (2 restoring steps per clock, 21 clocks)  ─►  RNE to FP16 = scale
   t_k = mn + (k + 1/2) * scale, k = 0..14 (one add per clock)
   each t_k rounded UP to FP16: smallest FP16 > t_k (even k), >= t_k (odd k)
   rounding unit: |t| -> msb -> 12-bit window + sticky -> round / ceil / saturate (4 stages)
   │  15 threshold keys + header
 PACK   ─► header word, then per value: 15 parallel 16-bit key compares -> thermometer -> q
```

Comparing x against the 15 thresholds is exact, with no divider per value:

- (x - zp)/scale > k + 1/2 is the same as x > t_k.
- x is an FP16 value, so x > t_k is the same as x >= (smallest FP16 > t_k).
- Round-half-to-even means "strictly above" for even k and "at or above" for odd k.
- The thresholds increase with k, so the 15 compare bits form a thermometer code.

The order key `x[15] ? ~x : x | 0x8000` makes FP16 order an unsigned compare. -0 is mapped to +0
at the input, so equal values have equal keys.

Throughput is 1 value/clk sustained (1.000 in `make full-rate`; on the board, bench mode measured
0.9014 before this change and the input is now never held off). The packer reads blocks back to back:
the engine's thresholds wait in one register set (thr_c) and move to a second set (thr_b) when value 0
of the block enters the compare stages, so the previous block's last values still use their own set.
The header travels down the pipe with value 0 and leaves on a clock with no data word due. The engine
(~53 clocks) and the fill (64 clocks) overlap with packing.

## 5. Resources

### 5.1 Measured: Gowin EDA place & route (whole `nanokv_top`)

From `results/nanokvCache.rpt.html` (Gowin V1.9.11.03 Education, GW1NR-LV9QN88PC6/I5, Sat Nov 28 16:45:15 2026):

| Resource (whole `nanokv_top`: both cores, bench generators, UART) | Used | Utilization |
|---|---|---|
| Logic (LUT + ALU + ROM16, plus RAM16 at 6 each) | 3,379 / 8,640 (2,271 LUT, 1,054 ALU, 0 ROM16, 9 RAM16) | 40% |
| Registers | 3,002 / 6,693 (2,999 logic FF, 3 I/O FF, 0 latches) | 45% |
| CLS | 2,734 / 4,320 | 64% |
| BSRAM | 2 SDPB | 8% |
| I/O ports | 11 / 71 | 16% |
| DSP | none reported | |

Per-core Gowin numbers were not broken out.

| Timing (`results/nanokvCache_tr_content.html`, setup model Slow 1.14V 85C C6/I5) | Value |
|---|---|
| `sys_clk` constraint | 27.000 MHz (37.037 ns) |
| Actual Fmax | **38.094 MHz** (10 logic levels) |
| Worst setup slack | +10.786 ns (`u_bench/a_icnt_26_s0` -> `u_comp/mm_mx_1_s0`) |
| Worst hold slack | +0.565 ns (`rsync_1_s0` -> `por_1_s1/RESET`, fast model 1.26V 0C) |
| Setup / hold violated endpoints, TNS | 0 / 0, 0.000 ns |

The worst setup path runs from the bench
generator's counter into the compressor's min/max register (`u_comp/mm_mx`).

### 5.2 Yosys 0.33 `synth_gowin` (per core, from `make synth`)

| Block | LUT1-4 | ALU | FF | RAM16 | BSRAM | DSP |
|---|---|---|---|---|---|---|
| kv_cache_decompressor (asym64) | 887 | 249 | 663 | 8 | 1 | 0 |
| kv_cache_compressor (asym64) | 2,176 | 648 | 1,405 | 0 | 1 | 0 |
| legacy sym32 decompressor | 331 | 118 | 176 | 8 | 1 | 0 |
| legacy sym32 compressor (rev 2) | 1,167 | 431 | 722 | 0 | 1 | 0 |

The decompressor is about 1,140 LUT4 + ALU, roughly 38% of the 3k budget. About a third of the
LUT1 cells are inverters that Yosys puts in front of ALU subtract/compare inputs. GowinSynthesis
usually folds those into the ALU. The compressor roughly doubled. Most of the growth is the 15
comparators and 2 x 15 threshold registers, plus the 43-bit engine. Whole top in nextpnr-gowin 0.6,
with buffers forced to LUT-RAM because that version cannot place GW1N-9C BSRAM: 6,508 / 8,640
slices, **Fmax 45.0 MHz post-route** against 27 MHz. The critical path is the engine's
fp16 -> fixed shifter. In Gowin EDA the two buffers go to BSRAM (2 SDPB), and the whole top uses
2,734 / 4,320 CLS (5.1). Gowin's Fmax is 38.094 MHz (5.1), lower than nextpnr's 45.0 MHz but 41% above 27 MHz.

## 6. Verification

| Check | Result |
|---|---|
| `make pytest`: RTL algorithms in Python (threshold quantizer, FP adder) vs float model | 0 mismatches. 8 seeds = 240k blocks and 77M decompressor values, including raw bit patterns |
| `python kv_ppl_eval.py --selftest` | eval asym model == `scale_calculator.py` (0 mismatches). The legacy sym32 check also passes |
| `make run` + seeds 2-8 at stall 0.1 / 0.5 / 0.7 + 3 x 1.5M frames | compressor and decompressor 0 mismatches. 288M values in total |
| `make pycheck`: Python file -> RTL | compressed and decompressed bytes identical (`cmp`) |
| `make smoke`, plus a 16,000-frame run | 0 errors with arbitrary headers: subnormal/negative zp, negative/subnormal scale, ±0, Inf/NaN, 65504. 1.000 value/clk |
| `make board`: `nanokv_top` through its UART pins | decompress 216 B -> 768 B, compress 512 B -> 144 B, echo 512 B, 0 errors |
| `make full-rate` | 1.000 value/clk end to end with the current compressor (0.901 before) |
| `make bench` | bench-mode report of `nanokv_top` checked against the Python model |
| `make lint` | clean |
| `nanokv_uart.py` against a pty-emulated board | decompress 442 KB -> 1.57 MB plus `--rebuild` == `compress --ref`. Compress 200 frames. Both PASS |

The stimulus includes the cases that matter for this format:

- narrow ranges far from zero (-60000 + small steps), which make large zero-points;
- constant blocks (scale 0);
- exact ties;
- blocks of ±65504, which would overflow to Inf without saturation;
- the double-rounding block from 2.1;
- subnormal and raw random FP16 bit patterns.

## 7. Notes carried over from phase one (still true)

- **4x is not reachable.** Any INT4 format with metadata is above 4 bits/value. asym64 is 3.56x,
  the same as sym32, because it doubles the metadata and halves the block count.
- **Board.** The Tang Nano 9K is a GW1NR-9 (8,640 LUT4, 26 BSRAM, 8 MB PSRAM). The GW2AR-18C is the 20K board.
- **Bandwidth figures are ratios.** The board moves 54 MB/s out of the decompressor core (measured in bench mode), and the
  UART (about 11.5 kB/s) is the bottleneck. The demo measures the byte ratio.
- **Grouping.** K per-channel (64 tokens of one channel) and V per-token (64 head_dim values of one
  token) are decided by the host layout. The hardware only sees "64 values that share a scale and a zero-point".
