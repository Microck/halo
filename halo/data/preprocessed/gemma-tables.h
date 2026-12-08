#pragma once
#include <limits.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>

typedef struct {
  int left, right, token;
} Merge;
typedef struct {
  char *symbols;
  int *offsets, *words, *ranks;
  unsigned word_mask, rank_mask;
  Merge *merges;
  _Atomic unsigned char *verified;
  unsigned char boundary[256][256], *special;
  int space_after_letter, ascii[128], bytes[256], ascii_pair[128][128], longest_special;
} GemmaModel;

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
static inline int lookup(const GemmaModel *model, const unsigned char *s,
                         int n) {
  unsigned slot = hash_text(s, n) & model->word_mask;
  while (model->words[slot]) {
    int id = model->words[slot] - 1;
    if (model->offsets[id + 1] - model->offsets[id] == n &&
        !memcmp(s, model->symbols + model->offsets[id], n))
      return id;
    slot = (slot + 1) & model->word_mask;
  }
  return -1;
}
static inline int rank_of(const GemmaModel *model, int a, int b) {
  unsigned slot = hash_pair(a, b) & model->rank_mask;
  while (model->ranks[slot]) {
    int rank = model->ranks[slot] - 1;
    if (model->merges[rank].left == a && model->merges[rank].right == b)
      return rank;
    slot = (slot + 1) & model->rank_mask;
  }
  return INT_MAX;
}
static inline int marker(const unsigned char *p, int n) {
  return n >= 3 && p[0] == 0xe2 && p[1] == 0x96 && p[2] == 0x81;
}
