#!/usr/bin/env python3
"""Make the data tools/space_check.js compares the browser code (space/clippy.js) with.

    $ESP32AI/.venv/bin/python tools/make_space_check.py
    node tools/space_check.js

tools/space_test/encode.txt: text and the token ids the tokenizers library gives it (the line format the
model was trained on, with every line in tools/lines.txt, 2,000 lines from the training
data and some awkward strings). space/check.txt (which the page's ?check also reads): seed, line, and the reply's token ids from
tools/space_check (the board's code), for the first 40 lines of tools/lines.txt. Builds
tools/space_check first.
"""
import json
import random
import subprocess
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "tools/space_test"
tok = Tokenizer.from_file(str(ROOT / "space/tokenizer.json"))
AVOID = [" letter", " letters", " Dear", "Dear"]
lines = [l.rstrip("\n") for l in open(ROOT / "tools/lines.txt") if l.strip()]
train = [l.rstrip("\n") for l in open(Path.home() / "dev/clippy-maker/out/train.txt") if l.strip()]
random.Random(0).shuffle(train)
odd = ["", " ", "  two  spaces ", "tabs\tand\nnewlines\n", "it's I'll we've they're I'd you'm",
       "naïve café – “quotes” — and ‘more’", "emoji 🎉🐍 and 中文", "123 4567 3.14 1,000,000",
       "ALL CAPS!!! ???", "x" * 300, "don't  stop", "Hello,world.How are you?"]
with open(HERE / "encode.txt", "w") as f:
    for t in lines + train[:2000] + odd:
        f.write(json.dumps([t, tok.encode(t).ids]) + "\n")
        p = f"User: {t}\nClippy:"
        f.write(json.dumps([p, tok.encode(p).ids]) + "\n")

subprocess.run(["cc", "-O2", "-ffp-contract=off", "-include", str(ROOT / "tools/space_check_math.h"),
                f"-I{ROOT / 'firmware/src'}", "-o", str(ROOT / "tools/space_check"),
                str(ROOT / "tools/space_check.c"), "-lm"], check=True)
check = lines[:40]
inp = ""
for i, l in enumerate(check):
    p = " ".join(map(str, tok.encode(f"User: {l}\nClippy:").ids))
    av = [w for w in AVOID if w.strip().lower() not in l.lower()]
    inp += f"{i + 1} {p}|" + ";".join(" ".join(map(str, tok.encode(w).ids)) for w in av) + "\n"
out = subprocess.run([str(ROOT / "tools/space_check"), str(ROOT / "firmware/model/model.bin")],
                     input=inp, capture_output=True, text=True, check=True).stdout.splitlines()
with open(ROOT / "space/check.txt", "w") as f:
    for i, (l, o) in enumerate(zip(check, out)):
        f.write(json.dumps([i + 1, l, [int(x) for x in o.split()]]) + "\n")
print(f"{len(lines) + 2000 + len(odd)} texts, {len(check)} replies")
