#!/usr/bin/env python3
"""Ask a trained Clippy model for replies, and flag any it copied from the training set.

    $ESP32AI/.venv/bin/python chat.py RUN.pt TOKENIZER.json ["a line" ...]

With no lines, uses a fixed set of new ones plus the first held-out (val.txt) lines.
"""
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ESP32AI = Path(os.environ.get("ESP32AI", Path.home() / "dev" / "esp32-ai"))
sys.path.insert(0, str(ESP32AI / "src"))
from model import Config, TinyLM  # noqa: E402

NAME = "Clippy"
EOT = "<|endoftext|>"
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


@torch.no_grad()
def reply(model, tok, line, temperature=0.5, top_k=40, max_new=90):
    ids = tok.encode(f"User: {line}\n{NAME}:").ids
    eot = tok.token_to_id(EOT)
    x = torch.tensor([ids])
    out = []
    for _ in range(max_new):
        logits, _ = model(x[:, -model.cfg.seq_len:])
        logits = logits[:, -1, :] / temperature
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
        t = torch.multinomial(F.softmax(logits, -1), 1)
        if t.item() == eot:
            break
        out.append(t.item())
        x = torch.cat([x, t], 1)
        if "\n" in tok.decode(out):
            break
    return tok.decode(out).strip()


def main():
    run, tokpath, *lines = sys.argv[1:]
    torch.manual_seed(0)
    ck = torch.load(run, map_location="cpu", weights_only=False)
    model = TinyLM(Config(**ck["cfg"]))
    model.load_state_dict(ck["state"])
    model.eval()
    tok = Tokenizer.from_file(tokpath)

    here = Path(__file__).parent
    train = (here / "out" / "train.txt").read_text()
    seen = {l.split(":", 1)[1].strip() for l in train.splitlines() if l.startswith(f"{NAME}:")}
    if not lines:
        val = (Path(tokpath).parent / "val.txt").read_text().split(EOT)
        held = [d.strip().splitlines()[0][len("User: "):] for d in val if d.strip()][:8]
        lines = NEW + held
    copies = 0
    for line in lines:
        r = reply(model, tok, line)
        copied = r in seen
        copies += copied
        print(f"User: {line}\n{NAME}: {r}{'   [copied]' if copied else ''}\n")
    print(f"{copies} of {len(lines)} replies copied word for word from training")


if __name__ == "__main__":
    main()
