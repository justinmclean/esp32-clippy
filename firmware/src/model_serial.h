// Receives the model over USB serial into PSRAM, for a board without it on the card.
// The board prints "SEND MODEL" every two seconds until it gets a line "MODEL <bytes>", then
// asks for it in PIECE-byte pieces (a 'K' before each; USB here drops bytes when the board's
// buffer is full instead of holding them back), reads that many bytes and answers "GOT <bytes> <fnv1a32 in hex>", or "BAD ..." on a timeout
// or a model ok() refuses. tools/run_timing.py is the other end.
#pragma once
#include <Arduino.h>
#include "esp_heap_caps.h"

static const long PIECE = 4096;

static const uint8_t *model_serial(bool (*ok)(const uint8_t *)) {
  char line[48];
  int n = 0;
  long size = 0;
  uint32_t last = 0;
  while (!size) {
    if (millis() - last > 2000) { Serial.println("SEND MODEL"); last = millis(); }
    while (!size && Serial.available()) {   // stop at the header: the model follows it
      char ch = Serial.read();
      if (ch == '\n' || ch == '\r') {
        line[n] = 0;
        n = 0;
        if (!strncmp(line, "MODEL ", 6)) size = atol(line + 6);
      } else if (n < 47) line[n++] = ch;
    }
    delay(5);
  }
  uint8_t *buf = (uint8_t *)heap_caps_aligned_alloc(16, size, MALLOC_CAP_SPIRAM);
  if (!buf) { Serial.println("BAD no room in PSRAM"); return NULL; }
  long got = 0;
  uint32_t t0 = millis(), seen = millis(), h = 2166136261u;
  long piece_end = 0;
  while (got < size && millis() - seen < 5000) {
    if (got == piece_end) {                       // ask for the next piece
      piece_end = got + PIECE < size ? got + PIECE : size;
      Serial.write('K');
      Serial.flush();
    }
    int a = Serial.available();
    if (a <= 0) { delay(1); continue; }
    int r = Serial.read(buf + got, a < piece_end - got ? a : piece_end - got);
    for (int i = 0; i < r; i++) h = (h ^ buf[got + i]) * 16777619u;
    got += r;
    seen = millis();
  }
  if (got != size) { Serial.printf("BAD got %ld of %ld bytes\n", got, size); heap_caps_free(buf); return NULL; }
  Serial.printf("GOT %ld %08lx in %lu ms\n", got, (unsigned long)h, (unsigned long)(millis() - t0));
  if (!ok(buf)) { Serial.println("BAD not the right model"); heap_caps_free(buf); return NULL; }
  return buf;
}
