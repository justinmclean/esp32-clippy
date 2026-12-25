#!/usr/bin/env python3
"""Turn out/train.txt into the token bins esp32-ai's train.py reads.

    $ESP32AI/.venv/bin/python prepare.py out/train.txt $ESP32AI/data/clippy [--vocab 4096]
        [--tokenizer $ESP32AI/data/tinystories/vocab-4096/tokenizer.json]

Shuffles the exchanges, holds 3% out for validation, trains a byte-level BPE on the
training ones, and writes train.bin, val.bin and tokenizer.json into <out>/vocab-N,
with val.txt beside them for sampling against.
"""
import argparse
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text")
    ap.add_argument("out")
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--tokenizer", help="use this tokenizer.json instead of training one")
    args = ap.parse_args()

    docs = [d.strip() for d in Path(args.text).read_text().split(EOT) if d.strip()]
    random.Random(0).shuffle(docs)
    n_val = int(len(docs) * 0.03)
    val, train = docs[:n_val], docs[n_val:]

    out = Path(args.out) / f"vocab-{args.vocab}"
    out.mkdir(parents=True, exist_ok=True)
    if args.tokenizer:
        tok = Tokenizer.from_file(args.tokenizer)
        assert tok.get_vocab_size() == args.vocab, "--vocab must match --tokenizer"
    else:
        tok = Tokenizer(models.BPE(unk_token=None))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(vocab_size=args.vocab, special_tokens=[EOT],
                                      initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tok.train_from_iterator(train, trainer=trainer)
    tok.save(str(out / "tokenizer.json"))
    eot = tok.token_to_id(EOT)

    for name, part in (("train", train), ("val", val)):
        ids = []
        for enc in tok.encode_batch([d + "\n" for d in part]):
            ids.extend(enc.ids)
            ids.append(eot)
        np.array(ids, dtype=np.uint16).tofile(out / f"{name}.bin")
        print(f"{name}: {len(part):,} exchanges, {len(ids):,} tokens")
    (out / "val.txt").write_text("".join(d + "\n" + EOT + "\n" for d in val))
    print(f"eot id {eot}, written to {out}")


if __name__ == "__main__":
    main()
