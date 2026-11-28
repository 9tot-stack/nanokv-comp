# gowin/: the Gowin EDA project and the bitstream that ran on the board

| File | What it is |
|---|---|
| `nanokvCache.fs` | Bitstream, Gowin V1.9.11.03 Education (81398), GW1NR-LV9QN88PC6/I5, CheckSum 0xB052, UserCode 0x0000B052, built Sat Nov 28 16:45 2026 (the same run as `results/nanokvCache.rpt.html`). MD5 `cd0433b4a3f11c34a1a57ad37835bc89`. This is the bitstream behind `results/bench.txt`, `decompress.txt` and `compress.txt` |
| `nanokvCache.gprj` | The original project file from the development PC, unchanged. Its RTL paths are absolute (`K:/FPGA/P1/KVCompressor/nanokv-comp/rtl/*.v`) and its constraints point to `src/` of the original project folder, so it only opens as-is on that PC |
| `nanokvCache_process_config.json` | The original project's process settings (from its `impl/` folder), unchanged. Key entries: `"Synthesize_tool" : "GowinSyn"`, `"Verilog_Standard" : "Vlg_Std_Sysv2017"`, `"TopModule" : ""` (top found automatically: `nanokv_top`), `"Run_Timing_Driven" : true`, `"Correct_Hold_Violation" : true`, `"Unused_Pin" : "As_input_tri_stated_with_pull_up"`, `"FORMAT" : "binary"` |
| `nanokv_portable_process_config.json` | Process settings for the portable project: the file Gowin made on first open, with `"Verilog_Standard"` changed from `"Vlg_Std_2001"` to `"Vlg_Std_Sysv2017"` (the only setting that differs from the original build besides the output name). Gowin reads it from `impl/` |
| `nanokv_portable.gprj` | The same file list with paths relative to this folder (`../rtl/*.v`, `../board/*.cst/.sdc`). Opens in Gowin EDA; needs the SystemVerilog setting below |

## Program the board with the prebuilt bitstream

```
openFPGALoader -b tangnano9k gowin/nanokvCache.fs        # SRAM, lost at power-off
openFPGALoader -b tangnano9k -f gowin/nanokvCache.fs     # write flash
```

or Gowin Programmer: Device GW1NR-9C, Operation "SRAM Program" or "embFlash Erase,Program", file `gowin/nanokvCache.fs`.
Then run the board commands in `results/README.md`; a correct build gives the same bench checksums
(`26ffde00 95612200`, `e06c1536 f807309c`).

## Rebuild

The RTL is SystemVerilog (`logic`, `always_ff`, `.name` port connections). Gowin's default for a new project is Verilog 2001,
which fails with `EX3863 Syntax error near '@'` and `'logic' is an unknown type`. Set SystemVerilog 2017 first:

1. Close Gowin EDA. Copy `gowin/nanokv_portable_process_config.json` to `gowin/impl/nanokv_portable_process_config.json`
   (create `impl/` if needed). Gowin reads the project's settings from that file.
2. Open `gowin/nanokv_portable.gprj` (Gowin EDA V1.9.11.03 or later). Check Project > Configuration > Synthesize >
   General: Verilog Language **System Verilog 2017**, top module empty or `nanokv_top`. If step 1 was skipped, set it here.
3. Run Synthesize and Place & Route. Expected (from `results/`): logic 3,379 / 8,640, 2 BSRAM, Fmax 38.094 MHz at 27 MHz.
4. The new bitstream is `gowin/impl/pnr/nanokv_portable.fs`.

**Verified 2026-11-28 22:06:** the portable project with this config built a bitstream whose content is identical to
`nanokvCache.fs`. Only the `//Created Time` header line differs; CheckSum 0xB052 is the same. Its P&R and timing reports
match `results/`: logic 3,379 / 8,640, 2 BSRAM, `sys_clk` 27.000 MHz from `board/tang_nano_9k.sdc`, Fmax 38.094 MHz, TNS 0.

Two timing numbers show up in a build. The **synthesis** report (`impl/gwsynthesis/*_syn.rpt.html`) is an estimate made
before place & route, without the SDC, at Gowin's default global frequency of 50 MHz. It showed 44.963 MHz and -2.241 ns
slack (`u_comp/c2_mode_1_s0` -> `u_comp/co_h_0_s0`, 13 logic levels). Ignore that one. The board clock is 27 MHz, and the
real result is the **timing analysis** report after place & route (`impl/pnr/*_tr_content.html`).

The `.gprj` built the RTL straight from `rtl/`, so the bitstream matches the RTL in this repo, provided `rtl/` was not
edited after 2026-11-28 16:45 (the newest RTL file is from 2026-11-28 06:45, `kv_cache_compressor.v`).
The constraints the original build used (`src/tang_nano_9k.cst`, `.sdc` in the original project folder) were not copied,
so a byte compare with `board/` is NOT VERIFIED. What the report shows does agree with `board/`: the pinout in
`results/nanokvCache.rpt.html` (clock 52, buttons 4/3, UART 17/18, LEDs 10/11/13/14/15/16, UART LVCMOS33, LEDs drive 8,
all pull-up) matches `board/tang_nano_9k.cst`, and the timing report's `sys_clk` (37.037 ns, fall at 18.518)
matches `board/tang_nano_9k.sdc`.
