#!/usr/bin/env python3
"""Stream data through the NanoKV-Comp demo bitstream on a Tang Nano 9K over UART.
Format: asym64 (zero-point INT4, one 36-byte frame per 64 values, see DESIGN.md).

  decompress  send a .nkv frame file (from scale_calculator.py compress), receive FP16.
              --rebuild FILE also puts the board's output back into the original
              (layer, K/V, head, token, dim) layout together with the FP16 window
              (<nkv>.win.f16) and the attention sinks (<nkv>.sink.f16), which stay on the host
              and never go to the board
  compress    send an FP16 file, receive .nkv frames   (press the mode button once: LED0 on)
              64 consecutive values of the file form one block
  echo        send an FP16 file, receive it back        (press the mode button twice: LED5 on)
              debug mode: checks the UART path and the 16-bit input packing on its own
  bench       on-chip throughput test, no input file   (press the mode button 3 times: LED0 and LED5 on)
              the board generates U*1024 blocks (--units U, default 64) for each core, runs both
              at full clock rate, and reports clock counts and output checksums, which are
              checked against the Python model. UART speed does not enter the measurement.

Every reply is checked bit for bit against the Python golden model. Bytes on each side
and the wall-clock rate are reported. At most 2 frames are in flight, because the board
has no UART flow control and each core buffers 2 frames.

Needs: pip install pyserial numpy.   Port: the second BL702 interface, usually
/dev/ttyUSB1 on Linux, /dev/tty.usbserial-*1 on macOS, or COMx on Windows.
"""
import argparse, sys, time
from collections import deque
import numpy as np
import serial
sys.path.insert(0, __import__("os").path.dirname(__file__))
import scale_calculator as sc

def diagnose_compress(x, got, expect):
    """Explain a compress-mode mismatch: which fields are wrong and how."""
    g = np.frombuffer(bytes(got), "<u4").reshape(-1, 9)
    e = np.frombuffer(bytes(expect), "<u4").reshape(-1, 9)
    n = min(len(g), len(e))
    g, e = g[:n], e[:n]
    gs, gz, gq = sc.unpack_frames(g.reshape(-1)); es, ez, eq = sc.unpack_frames(e.reshape(-1))
    ok_s = gs.view(np.uint16) == es.view(np.uint16)
    ok_z = gz.view(np.uint16) == ez.view(np.uint16)
    print("--- compress diagnostics ---")
    print(f"frames compared: {n}; header word correct: {100*(g[:, 0] == e[:, 0]).mean():.1f}%; "
          f"scales correct: {100*ok_s.mean():.1f}%; zero-points correct: {100*ok_z.mean():.1f}%; "
          f"INT4 values correct: {100*(gq == eq).mean():.1f}%")
    both = ok_s & ok_z
    if both.any():
        print(f"INT4 values correct in blocks whose header is correct: {100*(gq[both] == eq[both]).mean():.1f}%")
    if (~ok_z).any():
        print("  a wrong zero-point is the block minimum; check the min/max logic and Inf/NaN/-0 handling")
    d = (gq.astype(int) - eq.astype(int)).reshape(-1)
    vals, cnt = np.unique(d, return_counts=True)
    top = sorted(zip(cnt, vals), reverse=True)[:6]
    print("q error histogram (got - expected: count): " + ", ".join(f"{v:+d}: {c}" for c, v in top))
    bad = np.nonzero((g != e).any(axis=1))[0]
    if len(bad) == 0:
        return
    f = bad[0]
    print(f"first bad frame: {f}")
    print("  expected: " + " ".join(f"{w:08x}" for w in e[f]))
    print("  received: " + " ".join(f"{w:08x}" for w in g[f]))
    xf = x[f*64:(f+1)*64]
    tests = {
        "input bytes swapped in each FP16 value": xf.view(np.uint16).byteswap().view(np.float16),
        "input shifted by one byte": np.frombuffer(b"\0" + xf.tobytes()[:-1], np.float16),
        "previous frame's input": x[(f-1)*64:f*64] if f > 0 else None,
    }
    for name, xt in tests.items():
        if xt is None or len(xt) != 64:
            continue
        if np.array_equal(sc.pack_frames(*sc.quantize_blocks(xt.reshape(1, 64))).reshape(-1), g[f]):
            print(f"  -> the received frame equals the compression of the {name}")
            return
    print("  -> not explained by byte order, a one-byte shift or a stale frame. Run the same command")
    print("     twice and compare the output files: if they differ, the bitstream is not meeting timing")
    print("     or a register is not reset; if they are identical, the logic itself differs from the model.")

def rebuild(nkv, deq, out):
    """Board output (stream order) + host FP16 window -> original KV layout."""
    import json, os
    meta = json.load(open(nkv + ".json"))
    L, _, H, T, D = meta["shape"]; nq = meta["compressed_tokens"]
    S = meta.get("sinks", 0)                      # first S tokens are FP16 sinks; blocks start at token S
    groups = (meta["k_group"], meta["v_group"])
    kv = np.empty((L, 2, H, T, D), np.float16)
    if S:
        kv[:, :, :, :S, :] = np.fromfile(nkv + ".sink.f16", np.float16).reshape(L, 2, H, S, D)
    if T > S + nq:
        kv[:, :, :, S + nq:, :] = np.fromfile(nkv + ".win.f16", np.float16).reshape(L, 2, H, T - S - nq, D)
    n = nq * D // sc.BLOCK; i = 0
    if len(deq) < L * 2 * H * n * sc.BLOCK:
        print(f"--rebuild skipped: only {len(deq)} values received (use all frames)")
        return
    deq = deq.reshape(-1, sc.BLOCK)
    for l in range(L):
        for k in (0, 1):
            for h in range(H):
                kv[l, k, h, S:S + nq] = sc.from_blocks(deq[i:i + n], groups[k], nq, D); i += n
    kv.tofile(out)
    raw = kv.size * 2; stored = meta["compressed_bytes"] + meta["window_bytes"]
    print(f"rebuilt {out}: {T} tokens ({nq} from the board, {S} FP16 sinks, {T - S - nq} FP16 window), "
          f"{raw} B raw vs {stored} B stored = {raw / stored:.3f}x")

M32 = np.uint64(0xFFFFFFFF)

def _xs(a):
    """xorshift32 on a uint64 array of 32-bit values (same as nanokv_bench)."""
    a = a ^ ((a << np.uint64(13)) & M32)
    a = a ^ (a >> np.uint64(17))
    return a ^ ((a << np.uint64(5)) & M32)

def _fletcher(w):
    """s1 += w; s2 += s1_old (mod 2^32), as in nanokv_bench."""
    w = np.asarray(w, np.uint64)
    s1 = np.cumsum(w) & M32                       # exact in uint64 for < 2^32 words
    excl = (s1 - w) & M32                         # s1 before each word
    return int(s1[-1]), int(excl.sum(dtype=np.uint64) & M32)

def bench_expect(units):
    """Python model of both bench tests: (A s1, A s2, B s1, B s2)."""
    nb = (units or 256) * 1024
    i = np.arange(nb * 64, dtype=np.uint64)
    h = _xs(i); b = (i >> np.uint64(6)) & np.uint64(1)
    x = (((h >> np.uint64(31)) << np.uint64(15)) | (b << np.uint64(13)) | ((b ^ np.uint64(1)) << np.uint64(12))
         | (h & np.uint64(0xFFF))).astype(np.uint16).view(np.float16)
    frames = sc.pack_frames(*sc.quantize_blocks(x.reshape(-1, 64))).reshape(-1)
    a = _fletcher(frames)
    j = np.arange(nb * 9, dtype=np.uint64)
    h = _xs(j ^ np.uint64(0x9E3779B9))
    hdr = (((h >> np.uint64(31)) << np.uint64(31)) | (np.uint64(1) << np.uint64(29)) | (h & np.uint64(0x1FFF0000))
           | (np.uint64(1) << np.uint64(13)) | (h & np.uint64(0x1FFF)))
    words = np.where(j % np.uint64(9) == 0, hdr, h).astype(np.uint32)
    y = sc.dequantize_blocks(*sc.unpack_frames(words)).view(np.uint16).reshape(-1)
    return a + _fletcher(y)

def bench_report(rep, units, wall=None, clk_hz=27e6):
    """Check and print a 44-byte bench report. Returns True if it passes."""
    w = np.frombuffer(bytes(rep), "<u4").astype(np.int64)
    if len(w) != 11 or w[0] != 0x42564B4E:
        print(f"bad report ({len(rep)} B): {bytes(rep).hex()}")
        return False
    nb = int(w[1]); nv = nb * 64
    ok = nb == (units or 256) * 1024
    print(f"blocks per core: {nb}  ({nv} values, {nv * 2} B FP16 / {nb * 36} B compressed)")
    for name, cyc, stall, note in (
            ("compressor  ", w[2], w[3], "input held off (tready low)"),
            ("decompressor", w[6], w[7], "input buffer full (normal: it needs only 9 words per 64 clocks)")):
        print(f"{name}: {nv} values in {cyc} clocks = {nv / cyc:.4f} values/clk "
              f"= {nv / cyc * clk_hz / 1e6:.2f} Mvalues/s at {clk_hz / 1e6:g} MHz "
              f"({nv / cyc * clk_hz * 2 / 1e6:.1f} MB/s FP16)")
        print(f"              {note}: {stall} clocks")
    exp = bench_expect(units)
    got = (int(w[4]), int(w[5]), int(w[8]), int(w[9]))
    for name, g, e in (("compressor output  ", got[:2], exp[:2]), ("decompressor output", got[2:], exp[2:])):
        m = g == e; ok &= m
        print(f"{name} checksum {g[0]:08x} {g[1]:08x}  model {e[0]:08x} {e[1]:08x}  {'match' if m else 'MISMATCH'}")
    if w[10] & 3:
        print(f"frame_err flags set: compressor {w[10] >> 1 & 1}, decompressor {w[10] & 1}"); ok = False
    if wall is not None:
        t = max(w[2], w[6]) / clk_hz
        print(f"host wall time {wall * 1e3:.1f} ms for a {t * 1e3:.1f} ms run at {clk_hz / 1e6:g} MHz "
              f"(+ about {44 * 10 / 115200 * 1e3:.0f} ms UART report and USB latency)")
    return ok

def run_bench(port, baud, units, timeout):
    with serial.Serial(port, baud, timeout=timeout) as s:
        s.reset_input_buffer()
        t0 = time.perf_counter()
        s.write(bytes([units & 0xFF]))
        rep = s.read(44)
        wall = time.perf_counter() - t0
    if len(rep) != 44:
        sys.exit(f"got {len(rep)}/44 report bytes: is the board in bench mode (LED0 and LED5 on)?")
    return bench_report(rep, units, wall)

def run(port, baud, tx_frames, rx_len, expect, timeout, window=2):
    got = bytearray()
    sent = 0
    t0 = time.perf_counter()
    with serial.Serial(port, baud, timeout=timeout) as s:
        s.reset_input_buffer()
        inflight = deque()
        for i, fr in enumerate(tx_frames):
            while len(inflight) >= window:                  # frames in flight
                chunk = s.read(rx_len)
                if len(chunk) != rx_len:
                    sys.exit(f"timeout waiting for frame {inflight[0]} ({len(chunk)}/{rx_len} bytes)")
                got += chunk; inflight.popleft()
            s.write(fr); sent += len(fr); inflight.append(i)
        while inflight:
            chunk = s.read(rx_len)
            if len(chunk) != rx_len:
                sys.exit(f"timeout waiting for frame {inflight[0]}")
            got += chunk; inflight.popleft()
    dt = time.perf_counter() - t0
    bad = sum(1 for a, b in zip(got, expect) if a != b)
    print(f"sent {sent} B, received {len(got)} B in {dt:.2f} s "
          f"({sent/dt/1e3:.1f} kB/s in, {len(got)/dt/1e3:.1f} kB/s out)")
    print(f"byte ratio out/in = {len(got)/sent:.3f}   mismatching bytes: {bad}")
    return got, bad

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["decompress", "compress", "echo", "bench"])
    ap.add_argument("inp", nargs="?"); ap.add_argument("out", nargs="?")
    ap.add_argument("--units", type=int, default=64, help="bench: U*1024 blocks per core, 1..256 (256 = 0.6 s)")
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=115200, help="must match the BAUD parameter of the bitstream")
    ap.add_argument("--frames", type=int, default=0, help="limit number of frames (0 = all)")
    ap.add_argument("--timeout", type=float, default=2.0)
    ap.add_argument("--rebuild", help="decompress: write the full cache (board output + FP16 window)")
    a = ap.parse_args()
    if a.cmd == "bench":
        if not 1 <= a.units <= 256:
            sys.exit("--units must be 1..256")
        ok = run_bench(a.port, a.baud, a.units % 256, max(a.timeout, 3.0))
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    if not (a.inp and a.out):
        ap.error(f"{a.cmd} needs an input and an output file")

    if a.cmd == "decompress":
        words = np.fromfile(a.inp, "<u4")
        nf = len(words) // 9 if not a.frames else min(a.frames, len(words) // 9)
        words = words[:nf * 9]
        expect = sc.dequantize_blocks(*sc.unpack_frames(words)).tobytes()
        frames = [words[i*9:(i+1)*9].tobytes() for i in range(nf)]
        got, bad = run(a.port, a.baud, frames, 128, expect, a.timeout)
        if a.rebuild:
            rebuild(a.inp, np.frombuffer(bytes(got), np.float16), a.rebuild)
    elif a.cmd == "compress":
        x = np.fromfile(a.inp, np.float16)
        nf = len(x) // 64 if not a.frames else min(a.frames, len(x) // 64)
        x = x[:nf * 64]
        expect = sc.pack_frames(*sc.quantize_blocks(x.reshape(-1, 64))).tobytes()
        frames = [x[i*64:(i+1)*64].tobytes() for i in range(nf)]
        got, bad = run(a.port, a.baud, frames, 36, expect, a.timeout)
        if bad:
            diagnose_compress(x, got, expect)
    if a.cmd == "echo":
        x = np.fromfile(a.inp, np.uint8)
        nf = len(x) // 128 if not a.frames else min(a.frames, len(x) // 128)
        x = x[:nf * 128]
        frames = [x[i*128:(i+1)*128].tobytes() for i in range(nf)]
        got, bad = run(a.port, a.baud, frames, 128, x.tobytes(), a.timeout, window=1)
        if bad:
            gg = np.frombuffer(bytes(got), np.uint8)
            i = int(np.nonzero(gg != x[:len(gg)])[0][0])
            print(f"first wrong byte at offset {i}: sent {x[i:i+8].tobytes().hex()} got {gg[i:i+8].tobytes().hex()}")
    open(a.out, "wb").write(got)
    print("PASS" if bad == 0 else "FAIL")
    sys.exit(1 if bad else 0)

if __name__ == "__main__":
    main()
