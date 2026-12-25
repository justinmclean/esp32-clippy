/* Clippy on a computer with the device's inference code (esp32-ai runtime/llm.h), 4-bit
 * model.bin and 8-bit arithmetic, so replies are what the board would give.
 *
 *   cc -O2 -I$ESP32AI/runtime -o host/clippy host/clippy.c -lm
 *   echo "ids of 'User: ...\nClippy:'" | host/clippy model/model.bin [temperature] [seed]
 *
 * Reads one prompt per line from stdin as space-separated token ids (chat_c.py does the
 * encoding) and prints one reply per line. After a '|', the line may list token sequences to
 * discourage, separated by ';' (e.g. "2053;647 1804" for " letter" and " Dear").
 *
 *   clippy model.bin [temperature] [seed] [repeat penalty] [word penalty] [opening penalty]
 *
 * The penalties are taken off a token's logit before sampling, so they cost no extra
 * passes. Repeat: a token that would repeat a two-token run already in the reply. Word:
 * the last token of a listed sequence, when the tokens before it match. Opening: the first
 * token of the previous reply, as the first token of this one.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define LLM_INT8_ACT 1
#include "llm.h"
#include "vocab.h"

#define EOT_ID 0
#define TOP_K 40
#define MAX_NEW 90
#define MAX_SEQ 16

static uint64_t rng_state;
static uint32_t rnd(void) {
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
  return (uint32_t)rng_state;
}

static int sample(const float *logits, int n, float temperature) {
  int idx[TOP_K];
  float val[TOP_K], pr[TOP_K];
  int cnt = 0;
  for (int v = 0; v < n; v++) {
    float x = logits[v];
    if (cnt < TOP_K || x > val[TOP_K - 1]) {
      int i = cnt < TOP_K ? cnt++ : TOP_K - 1;
      while (i > 0 && val[i - 1] < x) { val[i] = val[i - 1]; idx[i] = idx[i - 1]; i--; }
      val[i] = x; idx[i] = v;
    }
  }
  float mx = val[0], sum = 0.f;
  for (int i = 0; i < cnt; i++) { pr[i] = expf((val[i] - mx) / temperature); sum += pr[i]; }
  float r = (rnd() / 4294967296.0f) * sum;
  for (int i = 0; i < cnt; i++) { r -= pr[i]; if (r <= 0.f) return idx[i]; }
  return idx[cnt - 1];
}

int main(int argc, char **argv) {
  if (argc < 2) {
    fprintf(stderr, "usage: clippy model.bin [temperature] [seed] [repeat penalty] [word penalty] [opening penalty] < ids\n");
    return 1;
  }
  float temperature = argc > 2 ? atof(argv[2]) : 0.4f;
  rng_state = (argc > 3 ? strtoull(argv[3], 0, 10) : 1) * 2654435761ULL + 1;
  float rep_pen = argc > 4 ? atof(argv[4]) : 1.5f, word_pen = argc > 5 ? atof(argv[5]) : 3.f;
  float open_pen = argc > 6 ? atof(argv[6]) : 2.f;
  int last_open = -1;                         /* first token of the previous reply */
  FILE *f = fopen(argv[1], "rb");
  if (!f) { fprintf(stderr, "can't open %s\n", argv[1]); return 1; }
  fseek(f, 0, SEEK_END);
  long n = ftell(f);
  fseek(f, 0, SEEK_SET);
  uint8_t *base = malloc(n);
  if (fread(base, 1, n, f) != (size_t)n) return 1;
  fclose(f);
  Model m;
  if (llm_load(base, &m) || m.out_vocab != VOCAB_N) { fprintf(stderr, "not the clippy model\n"); return 1; }
  llm_stage_core_int8_alloc(&m, malloc);
  void *head = malloc(llm_stage_int8_bytes(&m.out_head));
  llm_stage_int8(&m.out_head, head);
  Cfg *c = &m.c;
  int D = c->dim, L = c->n_layers, P = c->ple_dim, F = c->ffn, S = c->seq_len;
  Scratch s;
  s.x = malloc(D * 4); s.h = malloc((F > D ? F : D) * 4); s.qkv = malloc(3 * D * 4); s.att = malloc(D * 4);
  s.g1 = malloc(F * 4); s.g2 = malloc((P > F ? P : F) * 4); s.ple = malloc(L * P * 4);
  s.tmpP = malloc(L * P * 4); s.trow = malloc(L * P * 4); s.scores = malloc(S * 4);
  s.logits = malloc(m.out_vocab * 4);
  s.kcache = malloc((size_t)L * S * D * 4); s.vcache = malloc((size_t)L * S * D * 4);

  char line[8192];
  int seq[MAX_SEQ][4], seq_len[MAX_SEQ], out[MAX_NEW];
  while (fgets(line, sizeof line, stdin)) {
    int pos = 0, n_seq = 0, n_out = 0;
    char *bar = strchr(line, '|');
    if (bar) {
      *bar = 0;
      for (char *q = strtok(bar + 1, ";\n"); q && n_seq < MAX_SEQ; q = strtok(NULL, ";\n")) {
        int k = 0;
        for (char *e = q; *e && k < 4;) {
          while (*e == ' ') e++;
          if (!*e) break;
          seq[n_seq][k++] = (int)strtol(e, &e, 10);
        }
        if (k) seq_len[n_seq++] = k;
      }
    }
    for (char *t = strtok(line, " \n"); t && pos < S; t = strtok(NULL, " \n"))
      llm_forward(&m, atoi(t), pos++, &s);
    for (int step = 0; step < MAX_NEW && pos < S; step++) {
      if (step == 0 && open_pen > 0 && last_open >= 0) s.logits[last_open] -= open_pen;
      if (rep_pen > 0 && n_out >= 1)          /* tokens that would repeat a 2-token run */
        for (int i = 0; i + 1 < n_out; i++)
          if (out[i] == out[n_out - 1]) s.logits[out[i + 1]] -= rep_pen;
      for (int q = 0; q < n_seq && word_pen > 0; q++) {   /* listed words */
        int k = seq_len[q], ok = n_out >= k - 1;
        for (int j = 0; ok && j < k - 1; j++) ok = out[n_out - (k - 1) + j] == seq[q][j];
        if (ok) s.logits[seq[q][k - 1]] -= word_pen;
      }
      int tok = sample(s.logits, m.out_vocab, temperature);
      if (tok == EOT_ID) break;
      int len = VOCAB_OFF[tok + 1] - VOCAB_OFF[tok];
      if (memchr(VOCAB_BLOB + VOCAB_OFF[tok], '\n', len)) break;
      fwrite(VOCAB_BLOB + VOCAB_OFF[tok], 1, len, stdout);
      out[n_out++] = tok;
      llm_forward(&m, tok, pos++, &s);
    }
    if (n_out) last_open = out[0];
    printf("\n");
    fflush(stdout);
  }
  return 0;
}
