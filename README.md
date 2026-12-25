# ESP32 Clippy

An over-eager paperclip office helper on the M5Stack CoreS3. Pick something you're doing, or press **Random**, and a small model on the chip misreads it and offers help nobody asked for, written word by word with nothing off the chip.

| Pick a line | A reply |
|---|---|
| ![The list](docs/list.png) | ![A reply](docs/reply.png) |

[Try it in your browser](https://huggingface.co/spaces/jmclean/esp32-clippy-demo): the same model file and arithmetic, and you can type your own line.

## The model

`firmware/model/model.bin` (3.2 MB, 4-bit weights) and its tokeniser `firmware/model/tokenizer.json`. The same files with a model card are on Hugging Face: [jmclean/esp32-clippy](https://huggingface.co/jmclean/esp32-clippy).

- 6 transformer layers, width 128, in the per-layer embedding layout from [slvDev/esp32-ai](https://github.com/slvDev/esp32-ai): 6.2 million parameters, 2.5 million of them in the core.
- First trained on TinyStories for English, then fine-tuned on 25,424 exchanges (a line and a reply, on 111 everyday topics) written by Claude.
- Replies are sampled at temperature 0.4 from the 40 likeliest tokens, with three penalties taken off the scores before each pick: against repeating a two-token run, against offering a letter the line didn't mention, and against opening the same way as the last reply.
- On the CoreS3 it writes about 14 tokens a second, about 3.6 seconds a reply.

The inference code in `firmware/src` (`llm.h`, `llm_s3.h`, `llm_s3_dot.S`) is from [justinmclean/esp32-ai](https://github.com/justinmclean/esp32-ai) at commit `074f6bd`.

## Run it

Needs [PlatformIO](https://platformio.org) and an M5Stack CoreS3 or CoreS3 SE. From `firmware/`:

```
pio run -t upload_model
```

```
pio run -t upload
```

Tap a line to get a reply, **Again** for another, **Back** for the list. Over serial at 115200: a number picks that line, `random` a random one, `list` goes back, `time` answers the first 14 lines and prints the speed, and `shot` sends the screen to `tools/screenshot.py`.

The 252 lines are `tools/lines.txt` (30 written by hand in `tools/lines-own.txt`, the rest picked from the training data by `tools/pick_lines.py`). After changing them, run `tools/make_prompts.py` and upload the app again.

## In the browser

`space/` is the Hugging Face Space: `clippy.js` runs `model.bin` with the board's arithmetic in JavaScript, with its own byte-level BPE encoder for typed lines. To check it against the board's C code, token for token:

```
$ESP32AI/.venv/bin/python tools/make_space_check.py
```

```
node tools/space_check.js
```

## Train it

The scripts are in `training/`:

- `gen.py` writes the exchanges with Claude (through the API, or the Claude Code command line).
- `prepare.py` turns them into token files for esp32-ai's trainer, with TinyStories' tokeniser.
- `train.sh` trains on TinyStories, fine-tunes on the exchanges and exports into `firmware/model`.
- `chat_c.py`, `compare.py` and `fit.py` write and measure replies with the device's C code (`host/clippy.c`, built with `cc -O2 -I$ESP32AI/runtime -I../firmware/src -o host/clippy host/clippy.c -lm` from `training/`).

The model uses TinyStories' tokeniser, so retraining keeps the same token ids. A new tokeniser would mean regenerating `firmware/src/vocab.h` (made by esp32-ai's `firmware/esp32_tinystories/tools/generate_vocab.py`) and `firmware/src/prompts.h`, and uploading both the model and the app.

## Licence

MIT (`LICENSE`). The inference code is from slvDev/esp32-ai, MIT (`LICENSE-esp32-ai`).
