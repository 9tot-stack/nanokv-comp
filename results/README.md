# results/: hardware evidence

| File | What it is | Status |
|---|---|---|
| `nanokvCache.rpt.html` | Gowin EDA V1.9.11.03 place & route report, GW1NR-LV9QN88PC6/I5, Sat Nov 28 16:45:15 2026 | saved |
| `nanokvCache.tr.html`, `nanokvCache_tr_cata.html`, `nanokvCache_tr_content.html` | Gowin timing report (frame page, index, content; open `nanokvCache.tr.html`) | saved |
| `bench.txt` | `python nanokv_uart.py bench --port COMx --units 256` console output (converted from PowerShell UTF-16 to ASCII, text unchanged) | saved, PASS |
| `decompress.txt` | `python nanokv_uart.py decompress kv.nkv kv_board.f16 --port COMx --rebuild kv_board_full.f16` | saved, PASS |
| `compress.txt` | `python nanokv_uart.py compress kv.f16 kv_board.nkv --port COMx --frames 200` | saved, PASS |

Run the board commands from `sw/` (replace COMx with your port) and add `> ..\results\<name>.txt 2>&1`:
`2>&1` also captures error messages, which go to stderr. In PowerShell, `| Out-File -Encoding ascii ..\results\<name>.txt`
avoids the UTF-16 file that `>` writes.

## From the place & route report

| Resource (whole `nanokv_top`: both cores, bench generators, UART) | Used | Utilization |
|---|---|---|
| Logic (LUT + ALU + ROM16, plus RAM16 at 6 each) | 3,379 / 8,640 (2,271 LUT, 1,054 ALU, 0 ROM16, 9 RAM16) | 40% |
| Registers | 3,002 / 6,693 (2,999 logic FF, 3 I/O FF, 0 latches) | 45% |
| CLS | 2,734 / 4,320 | 64% |
| BSRAM | 2 SDPB | 8% |
| I/O ports | 11 / 71 | 16% |
| DSP | none reported | |

## From the timing report

| Timing (`results/nanokvCache_tr_content.html`, setup model Slow 1.14V 85C C6/I5) | Value |
|---|---|
| `sys_clk` constraint | 27.000 MHz (37.037 ns) |
| Actual Fmax | **38.094 MHz** (10 logic levels) |
| Worst setup slack | +10.786 ns (`u_bench/a_icnt_26_s0` -> `u_comp/mm_mx_1_s0`) |
| Worst hold slack | +0.565 ns (`rsync_1_s0` -> `por_1_s1/RESET`, fast model 1.26V 0C) |
| Setup / hold violated endpoints, TNS | 0 / 0, 0.000 ns |

## From bench.txt

```
blocks per core: 262144  (16777216 values, 33554432 B FP16 / 9437184 B compressed)
compressor  : 16777216 values in 16777341 clocks = 1.0000 values/clk = 27.00 Mvalues/s at 27 MHz (54.0 MB/s FP16)
              input held off (tready low): 0 clocks
decompressor: 16777216 values in 16777236 clocks = 1.0000 values/clk = 27.00 Mvalues/s at 27 MHz (54.0 MB/s FP16)
compressor output   checksum 26ffde00 95612200  model 26ffde00 95612200  match
decompressor output checksum e06c1536 f807309c  model e06c1536 f807309c  match
PASS
```

## From decompress.txt

```
sent 368640 B, received 1310720 B in 113.77 s (3.2 kB/s in, 11.5 kB/s out)
byte ratio out/in = 3.556   mismatching bytes: 0
rebuilt kv_board_full.f16: 512 tokens (320 from the board, 4 FP16 sinks, 188 FP16 window), 2097152 B raw vs 1155072 B stored = 1.816x
PASS
```

The rebuilt `kv_board_full.f16` and `kv_rec.f16` (from `scale_calculator.py compress --ref`; generated data, not in the repo) have the same MD5,
`97a62442ac128a1a10e9274d9af71027`; `fc /b` reported no differences.

## From compress.txt

```
sent 25600 B, received 7200 B in 2.33 s (11.0 kB/s in, 3.1 kB/s out)
byte ratio out/in = 0.281   mismatching bytes: 0
PASS
```

Both runs used 115200 baud, so the kB/s figures measure the UART, not the cores (see bench.txt for the core rate).
