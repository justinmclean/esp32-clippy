/* Replies from the board's code (llm.h with the 8-bit/16-bit attention cache and the
 * board's sampler and penalties), with a seeded random number generator, so the Space's
 * JavaScript (space/clippy.js) can be checked against it token for token.
 *
 *   cc -O2 -ffp-contract=off -include tools/space_check_math.h -Ifirmware/src \
 *      -o tools/space_check tools/space_check.c -lm
 *
 * -ffp-contract=off keeps each multiply and add rounded on its own, as JavaScript does (clang
 * on Apple silicon otherwise fuses them), and space_check_math.h gives the maths functions
 * JavaScript's rounding. Without either, last-bit differences grow through the 8-bit
 * rounding until a reply takes a different word.
 *   tools/space_check firmware/model/model.bin < lines.txt
 *
 * Each input line: seed, the prompt's token ids, then after '|' the sequences to discourage,
 * separated by ';'. Prints the reply's token ids, one reply per line. The previous reply's
 * first token carries over to the next line, as on the board.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define LLM_INT8_ACT 1
#define LLM_KV_QUANT 1
#include "llm.h"
#include "vocab.h"

#define EOT_ID 0
#define TOP_K 40
#define MAX_NEW 90
#define MAX_SEQ 16
static const float TEMPERATURE = 0.4f, REPEAT_PENALTY = 1.5f, WORD_PENALTY = 3.f,
                   OPENING_PENALTY = 2.f;

/* xorshift32, 24 bits as a float in [0, 1): the same numbers as clippy.js's rng() */
static uint32_t rs;
static float rnd(void) {
  rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
  return (float)(rs >> 8) / 16777216.f;
}

int main(int argc, char **argv) {
  if (argc < 2) { fprintf(stderr, "usage: space_check model.bin < lines\n"); return 1; }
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
  memset(&s, 0, sizeof s);
  s.x = malloc(D * 4); s.h = malloc((F > D ? F : D) * 4); s.qkv = malloc(3 * D * 4); s.att = malloc(D * 4);
  s.g1 = malloc(F * 4); s.g2 = malloc((P > F ? P : F) * 4); s.ple = malloc(L * P * 4);
  s.tmpP = malloc(L * P * 4); s.trow = malloc(L * P * 4); s.scores = malloc(S * 4);
  s.logits = malloc(m.out_vocab * 4);
  s.kcache = malloc((size_t)L * S * D * 4); s.vcache = malloc((size_t)L * S * D * 4);
  llm_kv_quant_bind(&m, &s, calloc(1, llm_kv_quant_bytes(&m)), NULL, NULL);

  char line[8192];
  int seq[MAX_SEQ][4], seq_len[MAX_SEQ], out[MAX_NEW], last_open = -1;
  while (fgets(line, sizeof line, stdin)) {
    int pos = 0, n_seq = 0, n_out = 0, ids[256], n_ids = 0;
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
    char *e = line;
    rs = (uint32_t)strtoul(e, &e, 10);
    if (!rs) rs = 1;
    for (;;) {
      while (*e == ' ') e++;
      if (*e < '0' || *e > '9' || n_ids >= S) break;
      ids[n_ids++] = (int)strtol(e, &e, 10);
    }
    for (int i = 0; i < n_ids; i++) llm_forward_prompt(&m, ids[i], pos++, &s, i == n_ids - 1);
    for (; n_out < MAX_NEW && pos < S;) {
      float *lg = s.logits;
      if (n_out == 0 && last_open >= 0) lg[last_open] -= OPENING_PENALTY;
      for (int i = 0; i + 1 < n_out; i++)
        if (out[i] == out[n_out - 1]) lg[out[i + 1]] -= REPEAT_PENALTY;
      for (int q = 0; q < n_seq; q++) {
        int k = seq_len[q], ok = n_out >= k - 1;
        for (int j = 0; ok && j < k - 1; j++) ok = out[n_out - (k - 1) + j] == seq[q][j];
        if (ok) lg[seq[q][k - 1]] -= WORD_PENALTY;
      }
      int tok = llm_sample_top_k(lg, m.out_vocab, TOP_K, TEMPERATURE, rnd());
      if (tok == EOT_ID || memchr(VOCAB_BLOB + VOCAB_OFF[tok], '\n', VOCAB_OFF[tok + 1] - VOCAB_OFF[tok])) break;
      out[n_out++] = tok;
      if (n_out == 1) last_open = tok;
      llm_forward(&m, tok, pos++, &s);
    }
    for (int i = 0; i < n_out; i++) printf(i ? " %d" : "%d", out[i]);
    printf("\n");
    fflush(stdout);
  }
  return 0;
}
