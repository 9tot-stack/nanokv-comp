# Legacy: symmetric INT4, 32-value blocks (sym32)

The first NanoKV-Comp RTL: `scale = fp16(absmax / 7)`, `q` in -7..7, two 18-byte blocks per
9-word frame. This version ran bit-exact on the Tang Nano 9K. It was replaced by asym64 (see
../../DESIGN.md) after the perplexity tests in ../../sw/PPL_RESULTS.md (+9.4% / +5.4% loss for
sym32 vs +0.4% / +0.9% for asym64_w128).

Kept for reference and for the symmetric variants of `sw/kv_ppl_eval.py --selftest`. Don't add
these files to the same Gowin project as `rtl/`, because the module names are the same. The demo top
`rtl/nanokv_top.v` works with either pair of cores. Use `sw/` here with a sym32 bitstream.
