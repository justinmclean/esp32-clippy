#!/usr/bin/env python3
"""Ask the exported 4-bit model (model/model.bin) for replies through host/clippy, the
device's inference code. Encodes each line with model/tokenizer.json.

    $ESP32AI/.venv/bin/python chat_c.py ["a line" ...]  [-t 0.4] [-s 1] [-n 1] [-m model]
        [-rp 1.5] [-wp 3] [-op 2] [-v]

-n N writes N replies per line and keeps the best by score() (1: no picking);
-v prints all N with their scores. -rp takes this much off the logit of a token that would
repeat a two-token run; -wp off the words in AVOID, unless the line itself uses them; -op off the previous reply's
first token, as this reply's first token.
"""
import re
import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

HERE = Path(__file__).parent
NEW = [
    "I'm writing a letter to my landlord.",
    "My code won't compile.",
    "I'm trying to sleep.",
    "Can you go away please?",
    "I'm making pancakes.",
    "The board is running out of memory.",
    "What's the weather like?",
    "I'm counting Bluetooth devices.",
]
STOP = set("""i im i'm a an the to my me you your is it its it's and or of in on at for with
this that be am are was just can can't cant do don't why what how again please help
won't wont will so like""".split())
CRUTCHES = ["letter", "dear sir", "font", "template"]   # the model's fallbacks
AVOID = [" letter", " letters", " Dear", "Dear"]          # discouraged while sampling


def words(s):
    return re.findall(r"[a-z']+", s.lower())


def stem(w):
    return w[:5]


def score(line, reply):
    """Higher is better: reuses the line's words, avoids fallbacks the line didn't ask
    for, doesn't repeat itself, and ends cleanly."""
    lw = {stem(w) for w in words(line) if w not in STOP and len(w) > 2}
    rw = words(reply)
    s = 2.0 * len(lw & {stem(w) for w in rw})
    low = reply.lower()
    s -= sum(2.0 for c in CRUTCHES if c in low and c not in line.lower())
    tri = [tuple(rw[i:i + 3]) for i in range(len(rw) - 2)]
    s -= 1.5 * (len(tri) - len(set(tri)))                  # repeated phrases
    big = [w for w in rw if len(w) > 3]
    s -= 0.5 * (len(big) - len(set(big)))                  # repeated words
    if not reply.rstrip().endswith((".", "!", "?")):
        s -= 1.0                                           # cut off or trailing
    return s


args = sys.argv[1:]
opt = {"-t": "0.4", "-s": "1", "-n": "1", "-m": "model", "-rp": "1.5", "-wp": "3", "-op": "2"}
for k in opt:
    if k in args:
        i = args.index(k); opt[k] = args[i + 1]; del args[i:i + 2]
verbose = "-v" in args
if verbose:
    args.remove("-v")
n = int(opt["-n"])
lines = args or NEW
tok = Tokenizer.from_file(str(HERE / opt["-m"] / "tokenizer.json"))


def prompt(l):
    p = " ".join(map(str, tok.encode(f"User: {l}\nClippy:").ids))
    avoid = [w for w in AVOID if w.strip().lower() not in l.lower()]
    if avoid:
        p += "|" + ";".join(" ".join(map(str, tok.encode(w).ids)) for w in avoid)
    return p + "\n"


ids = "".join(prompt(l) * n for l in lines)
out = subprocess.run([str(HERE / "host" / "clippy"), str(HERE / opt["-m"] / "model.bin"), opt["-t"], opt["-s"],
                      opt["-rp"], opt["-wp"], opt["-op"]],
                     input=ids, capture_output=True, text=True, check=True).stdout.splitlines()
for k, l in enumerate(lines):
    cands = sorted(((score(l, r), r.strip()) for r in out[k * n:(k + 1) * n]), key=lambda x: -x[0])
    print(f"User: {l}\nClippy: {cands[0][1]}")
    if verbose:
        for sc, r in cands:
            print(f"   {sc:+.1f}  {r}")
    print()
