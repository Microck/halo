#pragma once
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

typedef struct {
  int left, right, token;
} Merge;

/* One vocabulary symbol keyed by its length and two overlapping words that
 * together cover every byte of a symbol up to 16 bytes (see span_words).
 * Longer symbols also compare their bytes. `verified` records that the
 * ranked BPE loop has encoded exactly these bytes as this single ID. */
typedef struct {
  uint64_t first, last;
  uint32_t id;
  uint16_t length;
  _Atomic uint8_t verified;
  uint8_t used;
  uint64_t unused;
} PieceEntry;

/* A multi-token BPE result shared by every worker of one model. `meta` is
 * zero while the slot is empty, MULTI_BUSY while one worker writes it, and
 * otherwise length << 8 | count, published after the other fields. */
typedef struct {
  uint64_t first, last;
  _Atomic uint32_t meta;
  int ids[3];
} MultiEntry;
#define MULTI_BUSY UINT32_MAX
#define MULTI_PROBES 8

typedef struct {
  char *symbols;
  int *offsets;
  PieceEntry *pieces;
  /* Merge pairs packed as (rank + 1) << 40 | left << 20 | right, so a probe
   * compares one word. IDs must therefore stay below 2^20. */
  uint64_t *pairs;
  unsigned piece_mask, pair_mask, multi_mask;
  Merge *merges;
  MultiEntry *multi;
  unsigned char boundary[256][256], *special;
  int space_after_letter, ascii[128], bytes[256], ascii_pair[128][128], longest_special;
  /* Distinguishes this model from every earlier one in the process, so a
   * worker's span cache never serves results from another model. */
  unsigned long long generation;
} GemmaModel;

#define PAIR_KEY_MASK UINT64_C(0xffffffffff)
#define ID_LIMIT (1 << 20)

/* Two overlapping loads cover every byte of a span of up to 16 bytes. With
 * the length they form an exact key, including for embedded NULs. Requires
 * n >= 1. */
static inline void span_words(const unsigned char *s, int n, uint64_t *a, uint64_t *b) {
  *a = *b = 0;
  if (n >= 8) {
    memcpy(a, s, 8);
    memcpy(b, s + n - 8, 8);
  } else if (n >= 4) {
    memcpy(a, s, 4);
    memcpy(b, s + n - 4, 4);
  } else {
    *a = s[0];
    *b = s[n - 1];
    if (n == 3)
      *a |= (unsigned)s[1] << 8;
  }
}
static inline uint64_t span_hash(uint64_t a, uint64_t b, int n) {
  uint64_t h = (a ^ ((uint64_t)n << 56)) * UINT64_C(0x9e3779b97f4a7c15) +
               b * UINT64_C(0xbf58476d1ce4e5b9);
  return h ^ (h >> 32);
}
static inline unsigned hash_text(const unsigned char *p, int length) {
  unsigned h = 2166136261u;
  for (int i = 0; i < length; i++)
    h = (h ^ p[i]) * 16777619u;
  return h ^ (h >> 16);
}
static inline unsigned hash_pair(unsigned a, unsigned b) {
  unsigned h = a * 0x9e3779b1u + b * 0x85ebca77u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  return h ^ (h >> 15);
}
static inline PieceEntry *find_piece(const GemmaModel *model, const unsigned char *s, int n) {
  if (n <= 0 || n > UINT16_MAX)
    return NULL;
  uint64_t a, b;
  span_words(s, n, &a, &b);
  for (uint64_t slot = span_hash(a, b, n) & model->piece_mask;;
       slot = (slot + 1) & model->piece_mask) {
    PieceEntry *e = &model->pieces[slot];
    if (!e->used)
      return NULL;
    if (e->length == n && e->first == a && e->last == b &&
        (n <= 16 || !memcmp(s, model->symbols + model->offsets[e->id], n)))
      return e;
  }
}
static inline int lookup(const GemmaModel *model, const unsigned char *s, int n) {
  const PieceEntry *e = find_piece(model, s, n);
  return e ? (int)e->id : -1;
}
static inline int rank_of(const GemmaModel *model, int a, int b) {
  uint64_t key = ((uint64_t)a << 20) | (unsigned)b;
  for (unsigned slot = hash_pair(a, b) & model->pair_mask;;
       slot = (slot + 1) & model->pair_mask) {
    uint64_t entry = model->pairs[slot];
    if (!entry)
      return INT_MAX;
    if ((entry & PAIR_KEY_MASK) == key)
      return (int)(entry >> 40) - 1;
  }
}
static inline int marker(const unsigned char *p, int n) {
  return n >= 3 && p[0] == 0xe2 && p[1] == 0x96 && p[2] == 0x81;
}
