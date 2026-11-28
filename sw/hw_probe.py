#!/usr/bin/env python3
"""Hardware bring-up probe for the decompressor (board in decompress mode, LED0 off).
Sends a few hand-made frames whose correct output is obvious and shows what came back.
  py hw_probe.py --port COM17
Needs: pip install pyserial numpy."""
import argparse, os, sys
import numpy as np
import serial
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import scale_calculator as sc

H = lambda x: int(np.float16(x).view(np.uint16))
def frame(scale, zp, q):
    q = np.asarray(q, np.uint8).reshape(1, 64)
    return sc.pack_frames(np.array([scale], np.float16), np.array([zp], np.float16), q)

TESTS = [
    ("all q=0, zp=1.0, scale=0.5  -> every value 1.0", frame(0.5, 1.0, [0] * 64)),
    ("all q=0, zp=-2.0, scale=0.5 -> every value -2.0", frame(0.5, -2.0, [0] * 64)),
    ("q=0..15 repeated, scale=1.0, zp=0 -> 0,1,2..15", frame(1.0, 0.0, list(range(16)) * 4)),
    ("q=0..15 repeated, scale=1.0, zp=-8 -> -8,-7..7", frame(1.0, -8.0, list(range(16)) * 4)),
    ("all q=15, scale=0.25, zp=0.5 -> every value 4.25", frame(0.25, 0.5, [15] * 64)),
    ("q=0..15 repeated, scale=0.3, zp=-2.0 (real-looking)", frame(0.3, -2.0, list(range(16)) * 4)),
]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="COM17"); ap.add_argument("--baud", type=int, default=115200)
    a = ap.parse_args()
    ok = 0
    with serial.Serial(a.port, a.baud, timeout=3) as s:
        s.reset_input_buffer()
        for name, fr in TESTS:
            exp = sc.dequantize_blocks(*sc.unpack_frames(fr)).view(np.uint16).reshape(-1)
            s.write(fr.tobytes())
            raw = s.read(128)
            print(f"\n{name}")
            print("  header word:", f"{int(fr[0,0]):08x}", " data words:", " ".join(f"{int(w):08x}" for w in fr[0, 1:3]), "...")
            if len(raw) != 128:
                print(f"  TIMEOUT: got {len(raw)}/128 bytes (wrong mode? LED0 must be off, LED5 off)"); continue
            got = np.frombuffer(raw, np.uint16)
            good = bool((got == exp).all()); ok += good
            print("  expected:", " ".join(f"{v:04x}" for v in exp[:16]))
            print("  received:", " ".join(f"{v:04x}" for v in got[:16]), "  OK" if good else "  WRONG")
            if not good:
                print("  received 16..31:", " ".join(f"{v:04x}" for v in got[16:32]))
    print(f"\n{ok}/{len(TESTS)} probe frames correct")
    sys.exit(0 if ok == len(TESTS) else 1)

if __name__ == "__main__":
    main()
