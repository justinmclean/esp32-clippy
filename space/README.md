---
title: ESP32 Clippy
emoji: 📎
colorFrom: yellow
colorTo: gray
sdk: static
pinned: false
license: mit
models:
- jmclean/esp32-clippy
short_description: An over-eager paperclip helper from an ESP32 model
---

Try [ESP32 Clippy](https://huggingface.co/jmclean/esp32-clippy) in your browser: pick a line, type your own, or press Random, and a 6.2-million-parameter model (2.5 million in its core) offers help nobody asked for. The page loads the board's own `model.bin` (kept here as base64 text, `model.bin.b64`, so the Space serves it itself) and runs the same 4-bit arithmetic in JavaScript (`clippy.js`, a port of the board's `llm.h`), with the board's sampler and penalties. Tick "At the board's speed" to see it at an M5Stack CoreS3's pace.

The code for the board is at [justinmclean/esp32-clippy](https://github.com/justinmclean/esp32-clippy). Add `?check` to the page's address to compare 40 replies with the C code's, token for token.
