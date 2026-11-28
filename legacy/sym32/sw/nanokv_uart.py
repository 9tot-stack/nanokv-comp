#!/usr/bin/env python3
"""Stream data through the NanoKV-Comp demo bitstream on a Tang Nano 9K over UART.

  decompress  send a .nkv frame file (from scale_calculator.py compress), receive FP16
  compress    send an FP16 file, receive .nkv frames   (press the mode button once: LED0 on)
  echo        send an FP16 file, receive it back        (press the mode button twice: LED5 on)
              debug mode: checks the UART path and the 16-bit input packing on its own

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
    gs, gq = sc.unpack_frames(g.reshape(-1)); es, eq = sc.unpack_frames(e.reshape(-1))
    hdr_ok = (g[:, 0] == e[:, 0]).mean()
    sA = (gs.view(np.uint16) == es.view(np.uint16)).mean()
    nib_ok = (gq == eq).mean()
    print("--- compress diagnostics ---")
    print(f"frames compared: {n}; header word correct: {100*hdr_ok:.1f}%; "
          f"scales correct: {100*sA:.1f}%; INT4 values correct: {100*nib_ok:.1f}%")
    ok_scale = gs.view(np.uint16) == es.view(np.uint16)
    if ok_scale.any():
        sub = (gq[ok_scale] == eq[ok_scale]).mean()
        print(f"INT4 values correct in blocks whose scale is correct: {100*sub:.1f}%")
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
        s2, q2 = sc.quantize_blocks(xt.reshape(-1, 32))
        if np.array_equal(sc.pack_frames(s2, q2)[0].reshape(-1), g[f]):
            print(f"  -> the received frame equals the compression of the {name}")
            return
    print("  -> not explained by byte order, a one-byte shift or a stale frame. Run the same command")
    print("     twice and compare the output files: if they differ, the bitstream is not meeting timing")
    print("     or a register is not reset; if they are identical, the logic itself differs from the model.")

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
    ap.add_argument("cmd", choices=["decompress", "compress", "echo"])
    ap.add_argument("inp"); ap.add_argument("out")
    ap.add_argument("--port", default="/dev/ttyUSB1")
    ap.add_argument("--baud", type=int, default=115200, help="must match the BAUD parameter of the bitstream")
    ap.add_argument("--frames", type=int, default=0, help="limit number of frames (0 = all)")
    ap.add_argument("--timeout", type=float, default=2.0)
    a = ap.parse_args()

    if a.cmd == "decompress":
        words = np.fromfile(a.inp, "<u4")
        nf = len(words) // 9 if not a.frames else min(a.frames, len(words) // 9)
        words = words[:nf * 9]
        scale, q = sc.unpack_frames(words)
        expect = sc.dequantize_blocks(scale, q).tobytes()
        frames = [words[i*9:(i+1)*9].tobytes() for i in range(nf)]
        got, bad = run(a.port, a.baud, frames, 128, expect, a.timeout)
    elif a.cmd == "compress":
        x = np.fromfile(a.inp, np.float16)
        nf = len(x) // 64 if not a.frames else min(a.frames, len(x) // 64)
        x = x[:nf * 64]
        scale, q = sc.quantize_blocks(x.reshape(-1, 32))
        expect = sc.pack_frames(scale, q)[0].tobytes()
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
