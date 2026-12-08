#pragma once
#include <limits.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <string.h>

typedef struct {
  const unsigned char *vocab_bytes;
  const int32_t *vocab_offsets, *pairs;
  int32_t *words, *pair_index;
  unsigned word_mask, pair_mask;
  int special_count, longest_special;
  unsigned char pages[0x110000];
  _Atomic bool ready[0x1100];
} TekkenTables;

static inline unsigned hash_bytes(const unsigned char *p, int length) {
  unsigned hash = 2166136261u;
  for (int i = 0; i < length; i++)
    hash = (hash ^ p[i]) * 16777619u;
  return hash ^ (hash >> 16);
}
static inline unsigned hash_pair(unsigned a, unsigned b) {
  unsigned h = a * 0x9e3779b1u + b * 0x85ebca77u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  return h ^ (h >> 15);
}
static inline int tekken_lookup(const TekkenTables *table, const unsigned char *s, int n, unsigned hash) {
  unsigned at = hash & table->word_mask;
  while (table->words[at]) {
    int id = table->words[at] - 1;
    if (table->vocab_offsets[id + 1] - table->vocab_offsets[id] == n &&
        !memcmp(s, table->vocab_bytes + table->vocab_offsets[id], n))
      return id;
    at = (at + 1) & table->word_mask;
  }
  return -1;
}
static inline int tekken_rank_of(const TekkenTables *table, int a, int b) {
  unsigned at = hash_pair(a, b) & table->pair_mask;
  while (table->pair_index[at]) {
    int rank = table->pair_index[at] - 1;
    if (table->pairs[3 * rank] == a && table->pairs[3 * rank + 1] == b)
      return rank;
    at = (at + 1) & table->pair_mask;
  }
  return INT_MAX;
}
