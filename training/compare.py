#!/usr/bin/env python3
"""Put the same lines through two exported models and print the replies side by side.

    $ESP32AI/.venv/bin/python compare.py model model25 [-n 1] [-s 5]
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
LINES = [
    "I'm baking a birthday cake.", "My dog ate my homework.", "I'm learning to play the guitar.",
    "I need to fix the leaking tap.", "Help, I'm stuck in a traffic jam.",
    "I'm writing my wedding speech.", "Why is the printer jammed again?",
    "I'm going camping this weekend.", "I just quit my job.", "Can you help me with my taxes?",
    "I'm planting tomatoes.", "Is it Christmas yet?", "My code won't compile.",
    "The board is running out of memory.",
]
a, b, *opts = sys.argv[1:]


def replies(m):
    out = subprocess.run([sys.executable, str(HERE / "chat_c.py"), "-m", m, *opts, *LINES],
                         capture_output=True, text=True, check=True).stdout
    return [l[len("Clippy: "):] for l in out.splitlines() if l.startswith("Clippy: ")]


ra, rb = replies(a), replies(b)
for line, x, y in zip(LINES, ra, rb):
    print(f"User: {line}\n  {a}: {x}\n  {b}: {y}\n")
