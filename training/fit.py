#!/usr/bin/env python3
"""Rough measures of how well replies fit, on the first 200 held-out lines (val.txt).

    $ESP32AI/.venv/bin/python fit.py [N] [model ...] [-t 0.5 -rp 0 -wp 0 -op 0 to override chat_c.py defaults]

N replies per line, best kept by chat_c.py's score() (default 1). Counts replies that
reuse a word from the line, mention a letter the line didn't, repeat a phrase, or use a
word that never appears in out/train.txt. With
N > 1 the reuse count is partly circular: score() picks on reuse. Prints the first
SHOW picks for reading by hand.
"""
import subprocess
import sys
from pathlib import Path

EOT = "<|endoftext|>"
SHOW = 12
val = Path.home() / "dev/esp32-ai/data/clippy-ts/vocab-4096/val.txt"
lines = [d.strip().splitlines()[0][len("User: "):] for d in val.read_text().split(EOT) if d.strip()][:200]
src = Path("chat_c.py").read_text().split("args = sys.argv")[0]
ns = {'__file__': str(Path('chat_c.py').resolve())}
exec(src, ns)
known = {w.strip("'") for w in ns['words'](Path("out/train.txt").read_text())}      # every word in the training text
SHOW = int(__import__("os").environ.get("SHOW", SHOW))
n_best = sys.argv[1] if len(sys.argv) > 1 else "1"
rest = sys.argv[2:]
extra = [a for i, a in enumerate(rest) if a.startswith("-") or (i and rest[i - 1].startswith("-"))]
models = [a for a in rest if a not in extra] or ["model", "model25"]
for m in models:
    for seed in ("1", "2"):
        out = subprocess.run([sys.executable, "chat_c.py", "-m", m, "-n", n_best, "-s", seed, *extra, *lines],
                             capture_output=True, text=True, check=True).stdout
        reps = [l[8:] for l in out.splitlines() if l.startswith("Clippy: ")]
        fit = letter = rep = made = 0
        for l, r in zip(lines, reps):
            lw = {ns['stem'](w) for w in ns['words'](l) if w not in ns['STOP'] and len(w) > 2}
            fit += bool(lw & {ns['stem'](w) for w in ns['words'](r)})
            letter += ("letter" in r.lower() or "dear sir" in r.lower()) and "letter" not in l.lower()
            rw = ns['words'](r)
            tri = [tuple(rw[i:i + 3]) for i in range(len(rw) - 2)]
            rep += len(tri) != len(set(tri))
            made += any(w.strip("'") not in known for w in rw if w.strip("'"))
        n = len(reps)
        looks = sum(r.startswith("It looks like") for r in reps)
        opens = len({" ".join(r.split()[:4]) for r in reps})          # different first four words
        print(f"{m:8} best of {n_best} {' '.join(extra)}, seed {seed}: {n} replies, reuse a word from the line {fit/n:.0%}, "
              f"unasked letter {letter/n:.0%}, repeated phrase {rep/n:.0%}, made-up word {made/n:.0%}, 'It looks like' {looks/n:.0%}, openings {opens}")
        if seed == "1":
            for l, r in list(zip(lines, reps))[:SHOW]:
                print(f"    User: {l}\n    Clippy: {r}")
