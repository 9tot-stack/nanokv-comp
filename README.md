# NanoKV-Comp: INT4 KV-cache compression

![NanoKV-Comp block diagram](docs/block_diagram.svg)

cd sim && make
cd ../sw && python3 scale_calculator.py gen kv.f16
python3 scale_calculator.py compress kv.f16 kv.nkv --ref kv_rec.f16
python3 nanokv_uart.py decompress kv.nkv kv_board.f16 --port COM5 --rebuild kv_board_full.f16
python3 nanokv_uart.py bench --port COM5 --units 256
## Results at a glance

| | Result | Evidence |
|---|---|---|
| Compression | **3.05x** smaller KV cache at 2K context (3.56x on the INT4 part, 3.29x at 4K) | `sw/PPL_RESULTS.md` |
| Accuracy (WikiText-2, full test set) | **+0.167%** perplexity on Qwen2.5-0.5B, **+0.192%** on Llama 3.2 1B | `sw/ppl_*_s4_w128_full.json` |
| Throughput on the board | **1.0000 value/clk** for both cores, 27 Mvalues/s, 54 MB/s FP16 at 27 MHz | `results/bench.txt` |
| Bit-exactness on the board | decompress 368,640 B -> 1,310,720 B and compress 200 frames, **0 mismatching bytes**; rebuilt cache identical to the Python model | `results/decompress.txt`, `results/compress.txt` |
| Timing (Gowin, slow corner) | **Fmax 38.1 MHz** against 27 MHz, worst setup slack +10.8 ns, no violations | `results/nanokvCache_tr_content.html` |
| Area (whole demo top) | 3,379 / 8,640 logic (40%), 2 BSRAM, no DSP | `results/nanokvCache.rpt.html` |
| Reproducible | prebuilt bitstream, portable Gowin project (rebuilds the identical bitstream), pinned Python env | `gowin/`, `TOOLS.md` |

Scheme `s4_w128`: zero-point INT4 in 64-value blocks in hardware; the first 4 tokens (attention sinks) and the
newest 128 tokens stay FP16 on the host.

NanoKV-Comp is a standalone memory-bandwidth saver. It stores the KV cache as zero-point INT4:
one FP16 scale and one FP16 zero-point per 64 values (4.5 bit/value, **3.56x** smaller than FP16).
It expands the cache back to FP16 at one value per clock on the way to the NPU. The first 4 tokens (attention sinks)
and the newest 128 tokens stay in FP16 on the host (scheme `s4_w128`, chosen from the perplexity tests in
`sw/PPL_RESULTS.md`: +0.17% PPL on Qwen2.5-0.5B, +0.19% on Llama 3.2 1B, 3.05x at 2K context; without the
sinks, `asym64_w128`, it was +0.44% / +0.87%). It is not an NPU. It sits between
memory and compute, in the same place as a dynamic decompression engine.

Target: Sipeed Tang Nano 9K, Gowin **GW1NR-LV9QN88PC6/I5** (8,640 LUT4, 6,480 FF,
26 BSRAM, 20 multipliers, 64 Mbit PSRAM), 27 MHz onboard oscillator.

## Files

| Path | What it is |
|---|---|
| `rtl/kv_cache_decompressor.v` | INT4 -> FP16 core: `q*scale + zp` with one rounding, AXI-Stream 32b in / 16b out, 1 value/clk |
| `rtl/kv_cache_compressor.v` | FP16 -> INT4 core (min/max, exact scale, threshold quantizer), AXI-Stream 16b in / 32b out |
| `rtl/nanokv_top.v`, `rtl/uart_rx.v`, `rtl/uart_tx.v` | Board demo: UART loader <-> cores, mode button, LEDs |
| `board/tang_nano_9k.cst`, `board/tang_nano_9k.sdc` | Pin and clock constraints |
| `sw/scale_calculator.py` | Golden model, dummy KV-cache generator, compressor with FP16 window, error report, RTL-algorithm selftest |
| `sw/nanokv_uart.py` | Host tool: stream data through the board, check every byte, report bytes and rates, rebuild the full cache |
| `sw/hw_probe.py`, `sw/diag_decomp.py` | Board bring-up: hand-made test frames, and an explainer for a decompress mismatch |
| `sw/kv_ppl_eval.py`, `sw/PPL_RESULTS.md` | WikiText-2 perplexity of every variant on real models (GPU), and the results |
| `sim/tb_kv_decompressor.cpp`, `sim/nanokv_tb_top.sv`, `sim/Makefile` | Verilator testbench (compressor -> decompressor, C++ golden model) |
| `sim/tb_decomp_smoke.sv`, `sim/gen_vectors.py` | Icarus test of the decompressor alone (arbitrary headers: subnormal/negative zero-points, Inf/NaN, 65504) |
| `sim/tb_nanokv_top_uart.sv` | Board-level sim through the real UART pins, decompress / compress / echo |
| `sim/tb_bench.sv` | Board-level sim of bench mode (on-chip throughput test), `make bench` |
| `LICENSE` | Apache License 2.0 |
| `TOOLS.md` | Tool and package versions behind the results, Windows/WSL notes, Hugging Face access |
| `sw/requirements.txt`, `sw/requirements-ppl.txt` | Python packages for the host tools, and the pinned set for the perplexity eval |
| `docs/block_diagram.svg`, `.png` | Block diagram (host, UART, FPGA) |
| `DESIGN.md` | Data format, why the FP16 window stays on the host, datapaths, resources, verification |
| `legacy/sym32/` | The previous symmetric 32-value RTL and host tools (the version that ran on the board first) |
| `gowin/` | Gowin EDA project (original + portable `.gprj`) and the prebuilt bitstream `nanokvCache.fs` that ran on the board (see `gowin/README.md`) |
| `results/` | Hardware evidence: Gowin place & route report and timing report (see `results/README.md`) |

## Data format (summary, details in DESIGN.md)

A block is 64 UINT4 values plus an FP16 scale and an FP16 zero-point, 36 bytes. That is exactly one
9-word frame on the 32-bit bus: word 0 = `{zp, scale}`, words 1-8 = the 64 values. Value `8k+j`
sits in nibble `j` of word `1+k`. The rules are the same in RTL, C++ and Python, and in the perplexity eval:

```
zp    = min(x)                                     (Inf/NaN clamped to +/-65504, -0 -> +0)
scale = fp16_rne((max - min) / 15)                 0 if max == min, at least 2^-14 otherwise
q     = clamp(round_half_even((x - zp) / scale), 0, 15)
x'    = fp16_rne(q * scale + zp)                   one rounding of the exact value, saturates at 65504
```

The frame size, the UART protocol and the demo top are unchanged from the symmetric version. Only the
meaning of the bits changed. Old `.nkv` files from `legacy/sym32` are not compatible.

The FP16 window of the newest tokens is not in the IP. Those tokens never need converting, and the
host is the one that knows when a 64-token group is complete. DESIGN.md section 1 has the full reasoning.
`scale_calculator.py compress --window 128` (the default) keeps them in `<out>.win.f16`. The same goes for
the first 4 tokens, `--sinks 4` (the default), which go to `<out>.sink.f16`; the 64-token blocks then start at
token 4. `nanokv_uart.py decompress --rebuild` puts the cache back together. The RTL is unchanged.

## Verified results

These all come from runs in this repo's Makefile (`cd sim`):

| Check | Result |
|---|---|
| `make run`: 2,000 random frames, 30% random stalls on both ends | compressor and decompressor 0 mismatches against the C++ model |
| Seeds 2-8 at stall 0.1/0.5/0.7, plus 3 runs of 1.5M frames | all pass: 288M values in total, 0 mismatches |
| `make pycheck`: Python file -> RTL | compressed and decompressed bytes identical to Python (`cmp`) |
| `make smoke`: decompressor alone, arbitrary headers (also run with 16,000 frames) | 0 errors, **1.000 value/clk** at full rate |
| `make pytest`: the RTL's integer algorithms in Python vs the float model | 0 mismatches (77M decompressor values, 240k blocks over 8 seeds) |
| `make board`: nanokv_top driven through its UART pins | decompress 216 B -> 768 B, compress 512 B -> 144 B, echo 512 B -> 512 B, 0 errors |
| `make bench`: bench mode of nanokv_top, 1,024 blocks per core | 44-byte report checked against the Python model |
| `make full-rate`: compressor -> decompressor chain | 1.000 value/clk with the current compressor (0.901 before the back-to-back packer change) |
| `make lint` | Verilator `-Wall` clean |
| `kv_ppl_eval.py --selftest` | the perplexity eval's asym model == `scale_calculator.py`, 0 mismatches |
| Host tool vs emulated board (pty) | decompress 12,288 frames + `--rebuild`, compress 200 frames, PASS |

Resources (Yosys 0.33 `synth_gowin`; GowinSynthesis numbers will differ somewhat):

| Block | LUT4 | ALU | FF | BSRAM | DSP |
|---|---|---|---|---|---|
| kv_cache_decompressor | 887 (+8 RAM16 for the headers) | 249 | 663 | 1 | 0 |
| kv_cache_compressor | 2,176 | 648 | 1,405 | 1 | 0 |

The decompressor is about 1,140 LUT4 + ALU, under 40% of the 3k budget. The symmetric version was about 450.
The extra cost is the FP adder for the zero-point. The whole demo top routes in nextpnr-gowin 0.6 at
**Fmax 45.0 MHz post-route** against the 27 MHz target. That run forced the buffers into LUT-RAM,
because that nextpnr version cannot place GW1N-9C BSRAM.

On the board (Gowin EDA build, Tang Nano 9K at 27 MHz):

| Board run | Result |
|---|---|
| `nanokv_uart.py bench --units 256` (16,777,216 values per core, log `results/bench.txt`) | compressor 16,777,341 clocks, decompressor 16,777,236 clocks: both 1.0000 values/clk, 27.00 Mvalues/s, 54.0 MB/s FP16, checksums match the model, PASS |
| `decompress` of the 512-token file with 4 sinks + `--rebuild` (log `results/decompress.txt`) | 368,640 B -> 1,310,720 B, 0 mismatching bytes, PASS; rebuilt 512 tokens (320 from the board, 4 FP16 sinks, 188 FP16 window), 2,097,152 B raw vs 1,155,072 B stored = 1.816x; the rebuilt file is byte-identical to `compress --ref` (`fc /b kv_board_full.f16 kv_rec.f16`: no differences; same MD5) |
| `compress --frames 200` (log `results/compress.txt`) | 25,600 B -> 7,200 B, 0 mismatching bytes, PASS |
| Earlier: decompress 442,368 B -> 1,572,864 B | 0 mismatching bytes |

## Measured on hardware

Gowin EDA V1.9.11.03 Education, GW1NR-LV9QN88PC6/I5, place & route report `results/nanokvCache.rpt.html`
(created Sat Nov 28 16:45:15 2026):

| Resource (whole `nanokv_top`: both cores, bench generators, UART) | Used | Utilization |
|---|---|---|
| Logic (LUT + ALU + ROM16, plus RAM16 at 6 each) | 3,379 / 8,640 (2,271 LUT, 1,054 ALU, 0 ROM16, 9 RAM16) | 40% |
| Registers | 3,002 / 6,693 (2,999 logic FF, 3 I/O FF, 0 latches) | 45% |
| CLS | 2,734 / 4,320 | 64% |
| BSRAM | 2 SDPB | 8% |
| I/O ports | 11 / 71 | 16% |
| DSP | none reported | |

This is the Gowin result for the same top that nextpnr placed in 6,508 / 8,640 slices with LUT-RAM buffers;
in Gowin the buffers map to 2 BSRAM.

| Timing (`results/nanokvCache_tr_content.html`, setup model Slow 1.14V 85C C6/I5) | Value |
|---|---|
| `sys_clk` constraint | 27.000 MHz (37.037 ns) |
| Actual Fmax | **38.094 MHz** (10 logic levels) |
| Worst setup slack | +10.786 ns (`u_bench/a_icnt_26_s0` -> `u_comp/mm_mx_1_s0`) |
| Worst hold slack | +0.565 ns (`rsync_1_s0` -> `por_1_s1/RESET`, fast model 1.26V 0C) |
| Setup / hold violated endpoints, TNS | 0 / 0, 0.000 ns |

The worst setup path starts in the bench generator and ends in the compressor's min/max register.

`results/bench.txt` (`nanokv_uart.py bench --units 256`):

```
blocks per core: 262144  (16777216 values, 33554432 B FP16 / 9437184 B compressed)
compressor  : 16777216 values in 16777341 clocks = 1.0000 values/clk = 27.00 Mvalues/s at 27 MHz (54.0 MB/s FP16)
              input held off (tready low): 0 clocks
decompressor: 16777216 values in 16777236 clocks = 1.0000 values/clk = 27.00 Mvalues/s at 27 MHz (54.0 MB/s FP16)
compressor output   checksum 26ffde00 95612200  model 26ffde00 95612200  match
decompressor output checksum e06c1536 f807309c  model e06c1536 f807309c  match
PASS
```

Every row above except the earlier 442 KB run has its log in `results/` (`results/README.md`). `sw/hw_probe.py` is a quick board check with hand-made frames,
and `sw/diag_decomp.py` explains a decompress mismatch.

## Simulation

Needs Verilator 5, Icarus 12, GNU make, Python 3 with numpy, and optionally Yosys and nextpnr-gowin.
On Windows these are not installed by default (there is no `make`): run the `sim/` targets from WSL, e.g. Ubuntu with
`sudo apt install make verilator iverilog yosys python3-numpy`, then `cd /mnt/k/FPGA/P1/KVCompressor/nanokv-comp/sim`.
Ubuntu's packaged Verilator may be older than 5; build 5.x from source if `make` fails on the Verilator step.
The host tools in `sw/` and the board runs work from plain Windows Python.

```
cd sim
make            # Verilator TB, random KV data, dumps build/original.f16, compressed_rtl.bin, decompressed_rtl.f16
make pycheck    # Python golden file through the RTL, byte compare
make smoke      # decompressor alone, arbitrary headers
make pytest     # RTL algorithms vs golden model in Python
make board      # UART-level sim of the demo top
make trace      # VCD in wave.vcd
make synth pnr  # resource and timing check
```

The testbench takes `--frames N --seed S --stall P --in file.f16 --dump DIR`. It prints mismatches,
byte counts, the compression ratio, the quantization error against the original data (RMSE, max |err|, SNR)
and the throughput.

## Building for the board (Gowin EDA)

Quickest: program the prebuilt bitstream, `openFPGALoader -b tangnano9k gowin/nanokvCache.fs` (or Gowin Programmer).
It is the build behind every result in `results/`. To rebuild, follow `gowin/README.md`: copy `gowin/nanokv_portable_process_config.json` into `gowin/impl/`, then open
`gowin/nanokv_portable.gprj` (relative paths; verified to rebuild the same bitstream). Or make a new project. Either way step 3 below (SystemVerilog 2017) is required;
Gowin's default, Verilog 2001, fails on `logic` and `always_ff`:

1. New project. Device **GW1NR-LV9QN88PC6/I5** (series GW1NR, device GW1NR-9C, package QFN88P, speed C6/I5).
2. Add `rtl/*.v`, `board/tang_nano_9k.cst` and `board/tang_nano_9k.sdc`. Do not add `sim/`.
3. Project > Configuration > Synthesize: Verilog Language **SystemVerilog 2017**, top module `nanokv_top`.
   The cores use `logic`, `always_ff` and `always_comb`. No vendor IP is used. The buffers are inferred and carry
   `syn_ramstyle = "block_ram"` so they map to BSRAM.
4. Run Synthesize and Place & Route. Check that the timing report meets 27 MHz.
5. Program with Gowin Programmer, or `openFPGALoader -b tangnano9k impl/pnr/<project>.fs` (add `-f` to write flash).

Pins: clock 52; UART to the BL702 USB bridge on 17 (TX) and 18 (RX); LEDs on 10, 11, 13, 14, 15, 16 (active low);
buttons on 4 (reset) and 3 (mode), both active low. The S1/S2 silkscreen names are swapped between sources,
so if the buttons act the other way round, swap the two `IO_LOC` lines. The UART runs at 115200 8N1 by default.
Change `BAUD` in `nanokv_top` and pass `--baud` to the host tool to go faster. I haven't checked how fast the BL702 bridge can go.

Modes: the mode button steps decompress (LED0 and LED5 off) -> compress (LED0 on) -> echo (LED5 on)
-> bench (LED0 and LED5 on) -> decompress.
Echo is a debug mode that sends every 16-bit input value straight back, which tests the UART and the input packing on their own.
Bench is the on-chip throughput test: one start byte U makes the board generate U x 1024 blocks for each core, run both
at full clock rate and send back a 44-byte report (clock counts and checksums). UART speed does not enter the measurement.

LEDs: 0 = compress or bench mode, 1 = decompressor frame error, 2 = compressor frame error,
3 = UART overrun or framing error (sticky, cleared by the reset button), 4 = RX activity or bench running, 5 = echo or bench mode.

## Loading compressed data over UART

The examples use `COM5`. The port number is different on every PC: use the second BL702 port that Device Manager
shows for your board (on the development PC it was `COM17`), or `/dev/ttyUSB1` on Linux.

```
cd sw
pip install -r requirements.txt
python3 scale_calculator.py gen kv.f16                      # dummy KV cache: 2 layers x 8 heads x 512 tokens x 64 dim (2 MB)
python3 scale_calculator.py compress kv.f16 kv.nkv --ref kv_rec.f16
#   tokens 4..323 compressed (1310720 B -> 368640 B, 3.556x), 4 sink tokens FP16 in kv.nkv.sink.f16,
#   188 newest tokens FP16 in kv.nkv.win.f16; total 1.816x at this short context (512 tokens;
#   only whole 64-token blocks are compressed); prints SNR / relative error for K and V
python3 nanokv_uart.py decompress kv.nkv kv_board.f16 --port COM5 --rebuild kv_board_full.f16
#   board in decompress mode (LED0 off). Sends 36 B frames, gets 128 B back, checks every byte;
#   --rebuild merges the board output with the FP16 sinks and window: kv_board_full.f16 == kv_rec.f16
# press the mode button (LED0 on), then:
python3 nanokv_uart.py compress kv.f16 kv_board.nkv --port COM5 --frames 200
#   sends raw FP16 (64 consecutive values = one block), gets frames back, checks them against
#   scale_calculator.py. On a mismatch it prints which fields are wrong (scale, zero-point or
#   INT4 values), the first bad frame, and whether byte order, a one-byte shift or a stale frame explains it
# press the mode button again (LED5 on), then:
python3 nanokv_uart.py echo kv.f16 kv_echo.f16 --port COM5
# press the mode button again (LED0 and LED5 on), then:
python3 nanokv_uart.py bench --port COM5 --units 256
#   on-chip throughput of both cores (U x 1024 blocks each), checksums checked against the Python model
```

Use `--sinks 0 --window 0` to compress every token, as the old flow did (`--sinks 0` alone gives `asym64_w128`). The ratio grows with context: with the
4 sinks and the 128-token window (`s4_w128`) it is 3.05x at 2K tokens (3.07x without the sinks) and gets closer to 3.56x as the context gets longer.

Sanity check on timing: at 115200 baud, 8N1 moves at most 11.5 kB/s each way. If the tool reports a faster input
rate than that, the bytes were not sent at the baud rate the bitstream expects.

The BL702 shows up as two serial ports. The UART is normally the second one (`/dev/ttyUSB1`, or `COMx` on Windows).
There is no flow control, so the host keeps at most 2 frames in flight, which matches the 2-frame buffer in each core.
The stream order is `layer, K/V, head, block`. With the default grouping, K blocks run along tokens
(per-channel) and V blocks run along head_dim (per-token). The NPU-side consumer has to use the same layout.

The UART stands in for the PSRAM loader. In a real integration, `s_axis` of the decompressor connects to the
PSRAM or DMA read stream and `m_axis` connects to the NPU's KV port. The core does not depend on where the bytes come from.

## Measuring the bandwidth saving

There are three levels, and only the first two can be measured on this board.

1. **Bytes on the link (exact).** `nanokv_uart.py` prints bytes sent and received: 36 B in for
   128 B out per frame, a 3.556x ratio (plus the FP16 window, which `--rebuild` accounts for). This is the number that carries over to any memory system:
   the memory side moves 4.5 bit/value instead of 16.
2. **Core rate at 27 MHz (measured on the board).** `nanokv_uart.py bench --units 256` measured 1.0000 values/clk
   for both cores, 27.00 Mvalues/s or 54.0 MB/s of FP16, with checksums matching the model. The decompressor reads only
   9 words per 64 clocks (15.2 MB/s) for that. In simulation, `make smoke` shows 1.000 out/clk.
   On the board, 115200-baud UART (about 11.5 kB/s per direction) is the bottleneck, so the wall-clock rate
   the decompress / compress modes print measures the UART, not the core. Bench mode avoids the UART.
3. **Projection to a real model.** Llama 3.2 1B has 16 layers, 8 KV heads and head_dim 64, which works out to 32 KiB of K+V per token in FP16
   and 9 KiB compressed. Each decoded token reads the whole cache, so at context T and r tokens/s:

   ```
   BW_fp16 = 32 KiB x T x r          BW_nanokv = 9 KiB x T x r     (= BW_fp16 / 3.56)
   T = 4096, r = 20 tok/s:  2.7 GB/s  ->  0.75 GB/s
   ```

   With 4 FP16 sinks and the 128-token FP16 window (`s4_w128`): 4096 tokens = 3964 compressed + 132 FP16, 3.29x overall.
   A 4K cache is 128 MiB in FP16 and about 39 MiB stored (35 MiB of frames plus a 4 MiB window). Neither fits in this board's 8 MB PSRAM, so the demo
   streams a slice. The 2 MB dummy cache above (512 tokens) keeps 4 sinks + 188 window tokens in FP16, so the
   compressed part is 1.31 MB -> 360 KB (3.56x) and the whole file is 1.816x.

## Perplexity loss

`sw/kv_ppl_eval.py` measures WikiText-2 perplexity with every K and V tensor passed through the
quantizer (fake quant), against an FP16-KV baseline. `sw/PPL_RESULTS.md` has the numbers for
Qwen2.5-0.5B and Llama 3.2 1B. The eval's asym model is bit-exact with `scale_calculator.py` and so
with the RTL (`python kv_ppl_eval.py --selftest`). The hardware therefore gives the PPL that was measured.

One detail changed while building the RTL: the eval used to round `q*scale + zp` twice (float64 ->
float32 -> float16). It now rounds once, like the hardware. The two agree on all KV-like test data
and differ only on contrived blocks (DESIGN.md 2.1). To confirm the published s4_w128 numbers on your GPU
(`--dtype float16` and `--variants fp16,s4_w128` are the defaults):

Setup: `pip install -r sw/requirements-ppl.txt` (pinned versions, CUDA 12.6 torch). Llama 3.2 1B is gated on Hugging Face:
accept the Llama 3.2 Community License on the `meta-llama/Llama-3.2-1B` model page with your account, then run
`huggingface-cli login` with a read token (or set `HF_TOKEN`). Qwen2.5-0.5B needs no login. Runtime on a GTX 1650 Ti:
about 15 min (Qwen) and 34 min (Llama) per variant on the full test set.

```
python kv_ppl_eval.py --model Qwen/Qwen2.5-0.5B --dtype float16 --variants fp16,s4_w128
python kv_ppl_eval.py --model meta-llama/Llama-3.2-1B --dtype float16 --variants fp16,s4_w128
```

## Known limits

* 3.56x, not 4x, on the compressed part: any INT4 format with metadata is above 4 bit/value. The FP16
  sinks and window cost more at short contexts (s4_w128: 3.05x at 2K, 3.29x at 4K, 3.41x at 8K).
* The perplexity loss is about 0.2% on the two models tested (s4_w128), not 0.1%. 4 sinks + a 256 window
  gets +0.12% / +0.14% on a 40-chunk screen but costs ratio (2.68x at 2K). In-block Hadamard rotation and
  K-only 32-value blocks were tried and do not help (PPL_RESULTS.md).
* Both cores sustain 1 value/clk (27 M values/s at 27 MHz). Check it on the board with `nanokv_uart.py bench`.
* FP16 only. The BF16 option of the symmetric decompressor was dropped, because the zero-point
  format and the perplexity eval are FP16.
* The demo has no PSRAM controller. The UART replaces the PSRAM loader.
* Inf/NaN in the KV data is clamped to +/-65504 by the compressor, and -0 becomes +0.

## License

Copyright 2026 the NanoKV-Comp authors. Licensed under the Apache License, Version 2.0 (`LICENSE`).
You may use, modify and distribute the RTL, the host tools and the documentation under its terms; it includes
an express patent grant from contributors. Third-party models and datasets used by `sw/kv_ppl_eval.py`
(Qwen2.5, Llama 3.2, WikiText-2) keep their own licenses.
