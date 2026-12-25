# Model Card for ESP32 Clippy

A 6.2-million-parameter transformer (2.5 million in its core) that plays an over-eager
cartoon paperclip office helper on an ESP32-S3 microcontroller (M5Stack CoreS3). Tell it
what you're doing and it misreads it and offers help nobody asked for.

![A reply on the device](reply.png)

Try it in your browser: [jmclean/esp32-clippy-demo](https://huggingface.co/spaces/jmclean/esp32-clippy-demo).

## Model Details

### Model Description

The model reads a line in the layout `User: <line>` then `Clippy:` on the next line, and
writes one reply, ending at a newline or its end-of-text token. It runs on the ESP32-S3
with 4-bit weights at about 14 tokens a second.

- **Developed by:** Justin McLean
- **Model type:** decoder-only transformer with per-layer embeddings, byte-level BPE
  tokeniser with 4,096 tokens (learnt from TinyStories)
- **Language:** English
- **License:** MIT
- **Inference code:** [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai), a fork of
  [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai) (MIT)

### Model Sources

- **Repository:** https://github.com/justinmclean/esp32-clippy
- **Demo:** https://huggingface.co/spaces/jmclean/esp32-clippy-demo

## Uses

### Direct Use

Silly replies for fun, demos and learning, on an ESP32-S3 board or in a browser.

### Out-of-Scope Use

Anything that needs real help or accurate answers. The character is meant to be unhelpful.

## Bias, Risks, and Limitations

- Replies are meant to be bad, and often don't make sense.
- Measured on 200 held-out lines at the device's settings (two seeds): 40 to 44% of replies
  reuse a word from the line, 4 to 9% offer a letter nobody asked for, 1 to 2% repeat a
  phrase, and 6% contain a word that isn't in the training data.
- About 43% of replies open with "It looks like", the character's catchphrase.
- It learnt from lines up to 78 characters; longer lines are outside what it has seen.

### Recommendations

Use the device's settings: temperature 0.4, top-k 40, and three penalties taken off a
token's score before sampling: 1.5 against a token that would repeat a two-token run
already in the reply, 3 against " letter", " letters", " Dear" and "Dear" unless the line
uses them, and 2 against opening with the previous reply's first token.

## Files

- `model.bin`: the device model, 4-bit weights (3.2 MB).
- `tokenizer.json`: the byte-level BPE tokeniser (4,096 tokens).

## Training Details

### Training Data

- **English first:** TinyStories, short stories in simple English, tokenised with a
  4,096-token byte-level BPE learnt from them.
- **Then the character:** 25,424 exchanges (a line and a reply, 25,408 different) on 111
  everyday topics, written by Claude from a prompt describing the character: pops up
  uninvited, misreads what the person is doing, offers silly help; no swearing, cruelty,
  real people, brands or politics. Replies are one or two sentences, at most 35 words.
  3% of the exchanges are held out for validation.

### Training Procedure

Trained from random weights on TinyStories for 12,000 steps (batch 32 x 256 tokens, 98
million tokens; AdamW, learning rate 1e-3 with 200 warmup steps and cosine decay), then
fine-tuned on the exchanges for 2,000 steps (batch 16 x 256, learning rate 3e-4 with 100
warmup steps), on next-token prediction. The last 300 fine-tuning steps are
quantisation-aware: forward and backward use the weights rounded to 4 bits as the device
has them, and updates go to the full-precision weights.

#### Speeds, Sizes, Times

- 6.2 million parameters (2.5 million in the core, 3.1 million in the per-layer table);
  3.2 MB on the device at 4 bits
- About 60 minutes for the TinyStories run and 5 minutes for the fine-tune, on an Apple
  M3 MacBook
- On the device: about 14 tokens a second, and about 3.6 seconds a reply including reading
  the line

## Evaluation

### Results

- Held-out loss on the exchanges 2.17 (perplexity 8.8); on TinyStories, before the
  fine-tune, 1.97 (perplexity 7.1).
- The figures under Bias, Risks, and Limitations.

## Technical Specifications

### Model Architecture and Objective

6 transformer layers, width 128, 4 attention heads, SwiGLU feed-forward of width 785, RoPE
positions, per-layer embeddings of width 128, 4,096-token vocabulary. Context 256 tokens.
Next-token cross-entropy.

### Compute Infrastructure

- **Training:** Apple M3 MacBook (PyTorch, MPS)
- **Inference:** ESP32-S3 (M5Stack CoreS3) with 8 MB PSRAM

## Licence

MIT.
