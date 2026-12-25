#!/usr/bin/env python3
"""Pick the lines you can tell Clippy: the hand-written ones in tools/lines-own.txt, then two
short lines per topic from the generated training exchanges. Writes tools/lines.txt, which
make_prompts.py encodes.

    python tools/pick_lines.py ~/dev/clippy-maker/out/cli.jsonl

A line is kept if it is 12 to 30 characters (one row of the list), plain ASCII and ends in
. ? or !. Picks are random but fixed (seed 0).
"""
import collections
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PER_TOPIC = 2

own = [l.strip() for l in (HERE / "lines-own.txt").read_text().splitlines() if l.strip()]
by_topic = collections.defaultdict(set)
for row in map(json.loads, open(sys.argv[1])):
    u = row["user"].strip()
    if 12 <= len(u) <= 30 and u.isascii() and u[-1] in ".?!" and "\n" not in u:
        by_topic[row["topic"]].add(u)
rng = random.Random(0)
seen = {l.lower() for l in own}
picked = []
for topic in sorted(by_topic):
    cands = sorted(by_topic[topic])
    rng.shuffle(cands)
    n = 0
    for c in cands:
        if c.lower() not in seen and n < PER_TOPIC:
            picked.append(c); seen.add(c.lower()); n += 1
lines = own + picked
(HERE / "lines.txt").write_text("\n".join(lines) + "\n")
print(f"wrote tools/lines.txt: {len(own)} own + {len(picked)} from {len(by_topic)} topics = {len(lines)}")
