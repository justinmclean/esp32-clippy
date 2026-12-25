#!/usr/bin/env python3
"""Send the model to the app over USB, then have it answer every line and print the speed.

    ~/.platformio/penv/bin/python tools/run_timing.py [port] [model.bin] [--first | --load | --time]

Waits up to 60 s for the board to ask ("SEND MODEL"), sends firmware/model/model.bin,
checks the board's checksum, then prints the board's output until the summary line, or
for at most 10 minutes. --first stops after the first reply, to test start-up quickly; --load only sends the model,
for using the app on the screen. --time is for a board with the model already in flash or on
the card: it sends "time" straight away instead of waiting to send the model.
"""
import glob
import sys
import time
from pathlib import Path

import serial

HERE = Path(__file__).resolve().parent.parent
first = "--first" in sys.argv
if first:
    sys.argv.remove("--first")
load_only = "--load" in sys.argv
if load_only:
    sys.argv.remove("--load")
time_only = "--time" in sys.argv
if time_only:
    sys.argv.remove("--time")
port = sys.argv[1] if len(sys.argv) > 1 else sorted(glob.glob("/dev/cu.usbmodem*"))[0]
data = Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "firmware/model/model.bin").read_bytes()
h = 2166136261
for b in data:
    h = ((h ^ b) * 16777619) & 0xFFFFFFFF

p = serial.Serial(port, 115200, timeout=0.2)
buf, sent, end = b"", False, time.time() + 60
if time_only:
    time.sleep(1)
    p.read(1000000)
    p.write(b"time\n")
    sent, end = True, time.time() + 600
while time.time() < end:
    try:
        buf += p.read(4096)
    except serial.SerialException:              # the board restarted: show what it last said
        print(buf.decode(errors="replace"), flush=True)
        sys.exit(">>> the board dropped off USB")
    while b"\n" in buf:
        line, buf = buf.split(b"\n", 1)
        text = line.decode(errors="replace").rstrip()
        print(text, flush=True)
        if text == "SEND MODEL" and not sent:
            print(f">>> sending {len(data)} bytes, fnv1a {h:08x}", flush=True)
            p.write(f"MODEL {len(data)}\n".encode())
            t0 = time.time()
            for i in range(0, len(data), 4096):       # one piece per 'K' from the board
                k = p.read(1)
                while k != b"K":
                    if not k and time.time() - t0 > 60:
                        sys.exit(">>> the board stopped asking for pieces")
                    k = p.read(1)
                p.write(data[i:i + 4096])
            p.flush()
            print(f">>> sent in {time.time() - t0:.1f} s", flush=True)
            sent, end = True, time.time() + 600
        elif text.startswith("model loaded:"):
            if load_only:
                end = 0
            else:
                p.write(b"time\n")                 # answer every line and report the speed
        elif text.startswith("GOT "):
            print(">>> checksum " + ("matches" if text.split()[2] == f"{h:08x}" else "DIFFERS"), flush=True)
        elif first and text.startswith("--- "):
            end = 0
        elif text.startswith("BAD") or text.startswith("FATAL") or text.startswith("==="):
            if not text.startswith("=== Clippy"):
                end = 0
print(">>> done" if sent else ">>> the board never asked for the model", flush=True)
