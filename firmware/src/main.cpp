// Clippy on the M5Stack CoreS3: pick something you're doing from a list and Clippy offers to
// help, written word by word by a small model on the chip.
//
// The model is used in place from the "model" partition in flash (pio run -t upload_model),
// else read from /models/clippy/model.bin on the SD card into PSRAM, else sent over USB by
// tools/run_timing.py (model_serial.h). Sampling: temperature 0.4, top-k 40,
// and three penalties taken off the logits before sampling, which cost no extra model passes.
//
// Serial (115200): a number picks that line, "random" a random one, "list" goes back, "time" answers every line
// and prints the speed, "shot" sends the screen for tools/screenshot.py.

#include <M5Unified.h>
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "esp_random.h"
#include "esp_memory_utils.h"

#define LLM_INT8_ACT 1
#define LLM_PROFILE_NOW() esp_timer_get_time()   // only used with LLM_PROFILE
#include "llm_s3.h"     // the ESP32-S3 vector kernels; before llm.h
#include "llm.h"
#include "vocab.h"
#include "prompts.h"
#include "model_card.h"
#include "model_serial.h"

static const int EOT_ID = 0;
static const int MAX_NEW = 90;             // tokens per reply at most
static const float TEMPERATURE = 0.4f;
static const int TOP_K = 40;
static const float REPEAT_PENALTY = 1.5f;  // a token that would repeat a two-token run
static const float WORD_PENALTY = 3.0f;    // " letter", " Dear" and so on (prompts.h)
static const float OPENING_PENALTY = 2.0f; // the previous reply's first token, first again
static const size_t SRAM_RESERVE = 48 * 1024;

static Model model;
static Scratch s;

// ---- model -----------------------------------------------------------------

static void fatal(const char *msg) {
  Serial.printf("FATAL: %s\n", msg);
  M5.Display.fillScreen(TFT_BLACK);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextColor(TFT_RED, TFT_BLACK);
  M5.Display.setTextWrap(true);
  M5.Display.setCursor(4, 40);
  M5.Display.print(msg);
  while (1) delay(1000);
}
static void *ps_or_die(size_t n, const char *what) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_SPIRAM);
  if (!p) fatal(what);
  return p;
}
static void *sram_or_die(size_t n, const char *what) {
  void *p = heap_caps_malloc(n, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
  if (!p) fatal(what);
  return p;
}

static bool isClippy(const uint8_t *b) { return !llm_load(b, &model) && model.out_vocab == VOCAB_N; }

// Where the model starts inside the "model" partition when its lookup table doesn't list it:
// 0xA00000 in flash (custom_model_offset in platformio.ini) less the partition's 0x190000.
static const size_t MODEL_OFFSET = 0x870000;

static void load_model() {
  // Flash first (the "model" partition, by name through its lookup table), then the card.
  if (!model_flash("clippy", MODEL_OFFSET, isClippy) && !model_card("clippy", isClippy)) {
    M5.Display.drawString("No model on the card: waiting for it", 8, 110);
    M5.Display.drawString("over USB (tools/run_timing.py)", 8, 132);
    if (!model_serial(isClippy)) fatal("The model sent over USB is not the Clippy model.");
  }
  Cfg *c = &model.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  s.x      = (float *)sram_or_die(D * 4, "x");
  s.h      = (float *)sram_or_die((F > D ? F : D) * 4, "h");
  s.qkv    = (float *)sram_or_die(3 * D * 4, "qkv");
  s.att    = (float *)sram_or_die(D * 4, "att");
  s.g1     = (float *)sram_or_die(F * 4, "g1");
  s.g2     = (float *)sram_or_die((P > F ? P : F) * 4, "g2");
  s.ple    = (float *)sram_or_die(L * P * 4, "ple");
  s.tmpP   = (float *)sram_or_die(L * P * 4, "tmpP");
  s.trow   = (float *)sram_or_die(L * P * 4, "trow");
  s.scores = (float *)sram_or_die(S * 4, "scores");
  s.logits = (float *)ps_or_die((size_t)model.out_vocab * 4, "logits");
  llm_kv_quant_bind(&model, &s, ps_or_die(llm_kv_main_bytes(&model), "kv cache"),
                    ps_or_die(llm_kv_key_bytes(&model), "kv keys"),
                    sram_or_die(llm_kv_hot_bytes(&model), "kv temporaries"));
  size_t free_sram = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  int n = llm_s3_init(&model, NULL, 1, free_sram > SRAM_RESERVE ? free_sram - SRAM_RESERVE : 0);
  Serial.printf("model loaded: D=%d L=%d vocab=%d seq=%d, llm_s3_init %d, %u KB of weights in internal RAM\n",
                D, L, model.out_vocab, S, n, (unsigned)(llm_s3_sram_used / 1024));
}

// A reply, one token per call to gen_step() so the screen and touch keep working.
static struct {
  int p, out[MAX_NEW], n_out, pos;
  int64_t t_prompt, t_start;
} g;
static int last_open = -1;   // first token of the previous reply

static void gen_start(int p) {
  g.p = p; g.n_out = 0; g.pos = 0;
  int64_t t0 = esp_timer_get_time();
  for (int i = 0; i < PROMPT_LEN[p]; i++)
    llm_forward_prompt(&model, PROMPT_IDS[p][i], g.pos++, &s, i == PROMPT_LEN[p] - 1);
  g.t_start = esp_timer_get_time();
  g.t_prompt = g.t_start - t0;
}

// The next token, or -1 when the reply is finished.
static int gen_step() {
  if (g.n_out >= MAX_NEW || g.pos >= model.c.seq_len) return -1;
  float *lg = s.logits;
  int p = g.p, n = g.n_out, *out = g.out;
  if (n == 0 && last_open >= 0) lg[last_open] -= OPENING_PENALTY;
  for (int i = 0; i + 1 < n; i++)
    if (out[i] == out[n - 1]) lg[out[i + 1]] -= REPEAT_PENALTY;
  for (int q = 0; q < AVOID_N[p]; q++) {
    int k = AVOID_LEN[p][q], ok = n >= k - 1;
    for (int j = 0; ok && j < k - 1; j++) ok = out[n - (k - 1) + j] == AVOID_IDS[p][q][j];
    if (ok) lg[AVOID_IDS[p][q][k - 1]] -= WORD_PENALTY;
  }
  int tok = llm_sample_top_k(lg, model.out_vocab, TOP_K, TEMPERATURE, esp_random() / 4294967296.0f);
  if (tok == EOT_ID || memchr(VOCAB_BLOB + VOCAB_OFF[tok], '\n', VOCAB_OFF[tok + 1] - VOCAB_OFF[tok])) return -1;
  out[g.n_out++] = tok;
  if (g.n_out == 1) last_open = tok;
  llm_forward(&model, tok, g.pos++, &s);
  return tok;
}

// ---- screen ----------------------------------------------------------------

static int W, H;
static const int BAR_H = 32, ROW_H = 36;
static const uint16_t BAR_BG = 0x18E3;        // dark grey
static const uint16_t BUBBLE = 0xFFB6;        // pale yellow, like the original's tooltips
static const int BX = 8, BY = 66, BPAD = 10;  // the speech bubble
static int bubble_bottom() { return H - 8; }

static void paperclip(int x, int y, uint16_t c) {   // a small paperclip with eyes
  M5.Display.drawRoundRect(x, y, 14, 26, 7, c);
  M5.Display.drawRoundRect(x + 3, y + 5, 8, 17, 4, c);
  M5.Display.drawFastVLine(x + 3, y + 5, 10, BAR_BG);
  M5.Display.fillCircle(x + 4, y + 10, 2, TFT_WHITE);
  M5.Display.fillCircle(x + 10, y + 10, 2, TFT_WHITE);
  M5.Display.drawPixel(x + 5, y + 10, TFT_BLACK);
  M5.Display.drawPixel(x + 11, y + 10, TFT_BLACK);
}

static void button(int x, int w, const char *label, bool on) {
  M5.Display.fillRoundRect(x, 4, w, BAR_H - 8, 6, on ? TFT_DARKGREY : BAR_BG);
  M5.Display.setTextColor(on ? TFT_WHITE : BAR_BG);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextDatum(middle_center);
  M5.Display.drawString(label, x + w / 2, BAR_H / 2);
}

enum Bar { PLAIN, LIST_BAR, REPLY_BAR };   // paperclip; paperclip and Random; Back and Again

static void bar(const char *mid, Bar kind) {
  M5.Display.fillRect(0, 0, W, BAR_H, BAR_BG);
  M5.Display.setFont(&fonts::FreeSansBold9pt7b);
  M5.Display.setTextColor(TFT_YELLOW);
  if (kind == LIST_BAR) {
    M5.Display.setTextDatum(middle_left);
    M5.Display.drawString(mid, 32, BAR_H / 2);
  } else {
    M5.Display.setTextDatum(middle_center);
    M5.Display.drawString(mid, W / 2, BAR_H / 2);
  }
  if (kind == REPLY_BAR) { button(4, 70, "Back", true); button(W - 74, 70, "Again", true); }
  else paperclip(10, 3, TFT_LIGHTGREY);
  if (kind == LIST_BAR) button(W - 84, 80, "Random", true);
}

// The list of lines, scrolled by `scroll` pixels.
static int scroll = 0;
static int max_scroll() { int m = N_PROMPTS * ROW_H - (H - BAR_H); return m > 0 ? m : 0; }

static void draw_list() {
  M5.Display.startWrite();
  M5.Display.setClipRect(0, BAR_H, W, H - BAR_H);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextDatum(middle_left);
  for (int i = 0; i < N_PROMPTS; i++) {
    int y = BAR_H + i * ROW_H - scroll;
    if (y + ROW_H <= BAR_H || y >= H) continue;
    M5.Display.fillRect(0, y, W, ROW_H, i % 2 ? 0x10A2 : TFT_BLACK);
    M5.Display.setTextColor(TFT_WHITE);
    const char *t = PROMPT_TEXT[i];
    if (M5.Display.textWidth(t) <= W - 20) {
      M5.Display.drawString(t, 12, y + ROW_H / 2);
    } else {   // too wide: two lines in a smaller font, split at the space nearest the middle
      M5.Display.setFont(&fonts::Font2);
      int len = strlen(t), cut = -1;
      for (int k = 0; k < len; k++)
        if (t[k] == ' ' && (cut < 0 || abs(k - len / 2) < abs(cut - len / 2))) cut = k;
      char a[64];
      snprintf(a, sizeof a, "%.*s", cut, t);
      M5.Display.drawString(a, 12, y + ROW_H / 2 - 8);
      M5.Display.drawString(t + cut + 1, 12, y + ROW_H / 2 + 8);
      M5.Display.setFont(&fonts::FreeSans9pt7b);
    }
  }
  int end = BAR_H + N_PROMPTS * ROW_H - scroll;
  if (end < H) M5.Display.fillRect(0, end, W, H - end, TFT_BLACK);
  M5.Display.clearClipRect();
  M5.Display.endWrite();
}

static void show_list() {
  bar("Clippy", LIST_BAR);
  draw_list();
}

// Reply text, wrapped a word at a time into the bubble as it arrives.
static int cx, cy, line_h;
static char wbuf[96];
static int word_len, utf8_state;
static bool full;

static void flush_word() {
  if (!word_len || full) { word_len = 0; return; }
  wbuf[word_len] = 0;
  int w = M5.Display.textWidth(wbuf);
  if (cx + w > W - BX - BPAD && cx > BX + BPAD) { cx = BX + BPAD; cy += line_h; }
  if (cy + line_h > bubble_bottom() - 4) { full = true; word_len = 0; return; }
  M5.Display.drawString(wbuf, cx, cy);
  cx += w;
  word_len = 0;
}

static void put_char(char ch) {
  if (ch == ' ') {
    flush_word();
    if (cx > BX + BPAD) cx += M5.Display.textWidth(" ");
  } else if (word_len < (int)sizeof wbuf - 1) {
    wbuf[word_len++] = ch;
  }
}

// The fonts are ASCII: curly quotes and dashes become straight ones, other bytes are dropped.
static void put_bytes(const unsigned char *b, int n) {
  for (int i = 0; i < n; i++) {
    unsigned char c = b[i];
    if (c < 0x80) { utf8_state = 0; put_char(c); continue; }
    if (c == 0xE2) { utf8_state = 1; continue; }
    if (utf8_state == 1 && c == 0x80) { utf8_state = 2; continue; }
    if (utf8_state == 2) {
      if (c == 0x98 || c == 0x99) put_char('\'');
      else if (c == 0x9C || c == 0x9D) put_char('"');
      else if (c == 0x93 || c == 0x94) put_char('-');
    }
    utf8_state = 0;
  }
}

static void show_reply_screen(int p) {
  bar("Clippy", PLAIN);
  M5.Display.fillRect(0, BAR_H, W, H - BAR_H, TFT_BLACK);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextDatum(top_left);
  M5.Display.setTextColor(TFT_LIGHTGREY);
  M5.Display.drawString(PROMPT_TEXT[p], BX, BAR_H + 10);
  M5.Display.fillRoundRect(BX, BY, W - 2 * BX, bubble_bottom() - BY, 10, BUBBLE);
  M5.Display.fillTriangle(BX + 24, BY, BX + 40, BY, BX + 30, BY - 10, BUBBLE);
  M5.Display.setTextColor(TFT_BLACK, BUBBLE);
  M5.Display.drawString("...", BX + BPAD, BY + BPAD);
  cx = BX + BPAD; cy = BY + BPAD; line_h = M5.Display.fontHeight() + 3;
  word_len = 0; utf8_state = 0; full = false;
}

// ---- states ----------------------------------------------------------------

enum State { LIST, WRITING, DONE };
static State state = LIST;
static int picked = 0;

static void pick(int p) {
  picked = p;
  Serial.printf("\nUser: %s\nClippy:", PROMPT_TEXT[p]);
  show_reply_screen(p);
  gen_start(p);
  M5.Display.fillRect(BX + BPAD, BY + BPAD, 30, line_h, BUBBLE);   // clear the "..."
  state = WRITING;
}

static void finish() {
  float secs = (esp_timer_get_time() - g.t_start) / 1e6f;
  float rate = g.n_out / (secs > 0 ? secs : 1);
  flush_word();
  Serial.printf("\n--- %d tokens in %.2f s, %.1f tok/s; prompt of %d tokens %.0f ms ---\n",
                g.n_out, secs, rate, PROMPT_LEN[g.p], g.t_prompt / 1e3);
  char mid[24];
  snprintf(mid, sizeof mid, "%.1f tok/s", rate);
  bar(mid, REPLY_BAR);
  state = DONE;
}

static void step() {
  int tok = gen_step();
  if (tok < 0) { finish(); return; }
  Serial.write(VOCAB_BLOB + VOCAB_OFF[tok], VOCAB_OFF[tok + 1] - VOCAB_OFF[tok]);
  put_bytes(VOCAB_BLOB + VOCAB_OFF[tok], VOCAB_OFF[tok + 1] - VOCAB_OFF[tok]);
}

// The first lines, timed, without the screen.
// N_TIMED of them: the speed check tools/run_timing.py uses. Built with LLM_PROFILE (the
// profile env), it also prints where a generated token's time goes.
static const int N_TIMED = 14;
static void time_all() {
  int total = 0;
  int64_t gen = 0, pre = 0;
#ifdef LLM_PROFILE
  uint64_t pr[5] = {0};
#endif
  for (int p = 0; p < N_TIMED; p++) {
    Serial.printf("\nUser: %s\nClippy:", PROMPT_TEXT[p]);
    gen_start(p);
#ifdef LLM_PROFILE
    llm_profile_reset(&s);
#endif
    int tok;
    while ((tok = gen_step()) >= 0) Serial.write(VOCAB_BLOB + VOCAB_OFF[tok], VOCAB_OFF[tok + 1] - VOCAB_OFF[tok]);
    int64_t t = esp_timer_get_time() - g.t_start;
    Serial.printf("\n--- %d tokens in %.2f s, %.1f tok/s; prompt of %d tokens %.0f ms ---\n",
                  g.n_out, t / 1e6, g.n_out / (t / 1e6), PROMPT_LEN[p], g.t_prompt / 1e3);
    total += g.n_out; gen += t; pre += g.t_prompt;
#ifdef LLM_PROFILE
    pr[0] += s.profile.input_us; pr[1] += s.profile.attn_us; pr[2] += s.profile.ffn_us;
    pr[3] += s.profile.ple_us; pr[4] += s.profile.head_us;
#endif
  }
#ifdef LLM_PROFILE
  Serial.printf("\nPROFILE ms/token: input %.2f | attention %.2f | ffn %.2f | ple %.2f | head %.2f | "
                "sampling and the rest %.2f | total %.2f\n",
                pr[0] / 1e3 / total, pr[1] / 1e3 / total, pr[2] / 1e3 / total, pr[3] / 1e3 / total,
                pr[4] / 1e3 / total, (gen - pr[0] - pr[1] - pr[2] - pr[3] - pr[4]) / 1e3 / total, gen / 1e3 / total);
#endif
  Serial.printf("\n=== %d replies: %d tokens, %.1f tok/s, %.1f tokens a reply, %.2f s a reply with its prompt ===\n",
                N_TIMED, total, total / (gen / 1e6), (float)total / N_TIMED, (gen + pre) / 1e6 / N_TIMED);
}

#ifdef LLM_PROFILE
// Each part of one layer's feed-forward on its own, 100 times: the three matrices through
// the app's path (both cores) and on one core, a plain read of the same packed bytes, and the
// SiLU between them. Says where each matrix's weights live and how fast they're read.
static void ffn_bench() {
  static float x[1024], y[1024];
  for (int i = 0; i < 1024; i++) x[i] = (float)((i * 37 + 11) % 255 - 127) / 31.f;
  const QT *ts[3] = {&model.gate[0], &model.up[0], &model.down[0]};
  const char *names[3] = {"gate", "up", "down"};
  const int N = 100;
  for (int i = 0; i < 3; i++) {
    const QT *t = ts[i];
    const LlmS3Tensor *k = llm_s3_find(t);
    if (!k) { Serial.printf("FFN %s: not on the vector path\n", names[i]); continue; }
    size_t bytes = llm_s3_tensor_bytes(t, k->cf, k->cl);
    int64_t t0 = esp_timer_get_time();
    for (int r = 0; r < N; r++) llm_s3_matvec(t, x, y);
    int64_t both = (esp_timer_get_time() - t0) / N;
    float xs;
    quantize_act(x, t->cols, llm_s3_xq, &xs);
    t0 = esp_timer_get_time();
    for (int r = 0; r < N; r++) llm_s3_range(k, llm_s3_xq, xs, y, 0, t->rows);
    int64_t one = (esp_timer_get_time() - t0) / N;
    volatile uint32_t sum = 0;
    const uint32_t *w = (const uint32_t *)k->w;
    t0 = esp_timer_get_time();
    for (int r = 0; r < N; r++) { uint32_t a = 0; for (size_t j = 0; j < bytes / 4; j++) a += w[j]; sum += a; }
    int64_t rd = (esp_timer_get_time() - t0) / N;
    Serial.printf("FFN %s: %d x %d, group %d (%d groups, chunks %d/%d), %u bytes in %s: "
                  "both cores %lld us, one core %lld us, plain read %lld us (%.1f MB/s)\n",
                  names[i], t->rows, t->cols, t->group, t->n_groups, k->cf, k->cl, (unsigned)bytes,
                  esp_ptr_external_ram(k->w) ? "PSRAM" : "internal RAM", both, one, rd, bytes / (float)rd);
  }
  // The same number of bytes read from the model as stored (in flash when it loaded from there).
  {
    const QT *t = &model.up[0];
    size_t bytes = (size_t)t->rows * t->row_bytes;
    const uint32_t *w = (const uint32_t *)t->codes;
    volatile uint32_t sum = 0;
    int64_t t0 = esp_timer_get_time();
    for (int r = 0; r < N; r++) { uint32_t a = 0; for (size_t j = 0; j < bytes / 4; j++) a += w[j]; sum += a; }
    int64_t rd = (esp_timer_get_time() - t0) / N;
    Serial.printf("FFN up as stored: %u bytes in %s: plain read %lld us (%.1f MB/s)\n", (unsigned)bytes,
                  esp_ptr_external_ram(w) ? "PSRAM" : esp_ptr_in_drom(w) ? "flash" : "internal RAM", rd, bytes / (float)rd);
  }
  int F = model.c.ffn;
  int64_t t0 = esp_timer_get_time();
  for (int r = 0; r < N; r++) for (int i = 0; i < F; i++) y[i] = silu(x[i]) * x[i + 1];
  Serial.printf("FFN silu x %d: %lld us\n", F, (esp_timer_get_time() - t0) / N);
}
#endif

static void shot() {   // the screen as RGB565 rows
  static uint16_t row[320];
  Serial.setTxTimeoutMs(1000);
  Serial.printf("SHOT %d %d\n", W, H);
  for (int y = 0; y < H; y++) {
    M5.Display.readRect(0, y, W, 1, row);
    Serial.write((const uint8_t *)row, W * 2);
  }
  Serial.flush();
  Serial.setTxTimeoutMs(0);
}

static void command(const char *line) {
  int n = atoi(line);
  if (n >= 1 && n <= N_PROMPTS) { pick(n - 1); return; }
  if (!strcmp(line, "list")) { state = LIST; show_list(); }
  else if (!strcmp(line, "random")) pick(esp_random() % N_PROMPTS);
  else if (!strcmp(line, "time")) { time_all(); state = LIST; show_list(); }
  else if (!strcmp(line, "shot")) shot();
#ifdef LLM_PROFILE
  else if (!strcmp(line, "ffn")) ffn_bench();
#endif
}

void setup() {
  auto cfg = M5.config();
  M5.begin(cfg);
  Serial.setRxBufferSize(16384);   // the model can come over USB
  Serial.begin(115200);
  // With nothing on USB reading, a write would wait out a timeout: 2 tok/s instead of 13.
  // Drop what doesn't fit instead; shot() turns waiting back on while it sends the screen.
  Serial.setTxTimeoutMs(0);
  M5.Display.setRotation(1);
  W = M5.Display.width();
  H = M5.Display.height();
  M5.Display.fillScreen(TFT_BLACK);
  bar("Clippy", PLAIN);
  M5.Display.setFont(&fonts::FreeSans9pt7b);
  M5.Display.setTextDatum(top_left);
  M5.Display.setTextColor(TFT_WHITE);
  M5.Display.drawString("Loading the model...", 8, 80);
  Serial.println("\n=== Clippy ===");
  load_model();
  show_list();
}

void loop() {
  M5.update();
  auto t = M5.Touch.getDetail();
  if (state == LIST) {
    if (t.isFlicking() || t.isDragging()) {
      int ns = scroll - t.deltaY();
      ns = ns < 0 ? 0 : ns > max_scroll() ? max_scroll() : ns;
      if (ns != scroll) { scroll = ns; draw_list(); }
    } else if (t.wasClicked() && t.y >= BAR_H) {
      int i = (t.y - BAR_H + scroll) / ROW_H;
      if (i >= 0 && i < N_PROMPTS) pick(i);
    } else if (t.wasClicked() && t.x > W - 90) {
      pick(esp_random() % N_PROMPTS);
    }
  } else if (t.wasClicked() && t.y < BAR_H) {
    if (t.x < 90) { if (state == WRITING) finish(); state = LIST; show_list(); }
    else if (t.x > W - 90 && state == DONE) pick(picked);
  }
  if (state == WRITING) step();

  static char line[16];
  static int n = 0;
  while (Serial.available()) {
    char ch = Serial.read();
    if (ch == '\n' || ch == '\r') { line[n] = 0; if (n) command(line); n = 0; }
    else if (n < 15) line[n++] = ch;
  }
  if (state != WRITING) delay(10);
}
