#pragma once
#include <limits.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <string.h>

/* Ordinary tokens of up to 16 bytes keyed by their exact bytes, so a
 * single-token piece resolves with one probe sequence in one table. */
typedef struct {
  uint64_t key;
  int32_t id, length;
} ShortSlot;
typedef struct {
  uint64_t head, tail;
  int32_t id, length;
} MediumSlot;
/* One write-once BPE result shared by every worker of a launch. A worker claims an
 * empty slot (state 0 to 1), fills it and publishes it with release order (state 2);
 * state 3 marks a claimed slot whose result does not fit. The same table as the
 * gpt-oss encoder's. */
enum { SHARED_BITS = 21, SHARED_BYTES = 22, SHARED_IDS = 8, SHARED_PROBES = 4 };
typedef struct {
  _Atomic uint32_t state;
  unsigned char length, count, bytes[SHARED_BYTES];
  int32_t ids[SHARED_IDS];
} __attribute__((aligned(64))) SharedPiece;
typedef struct {
  ShortSlot *short_slots;
  MediumSlot *medium_slots;
  unsigned short_mask, medium_mask;
  const unsigned char *vocab_bytes;
  const int32_t *vocab_offsets, *pairs;
  int32_t *words;
  /* Merge pairs packed as left | right << 21 | (rank + 1) << 42, so one probe
   * yields the rank. Byte pairs, the first lookups of every merge loop, use a
   * direct table instead. */
  uint64_t *pair_slots;
  int32_t *byte_ranks;
  SharedPiece *shared;
  unsigned word_mask, pair_mask;
  int special_count, longest_special;
  /* Byte classes for the ASCII path: page 0 flags below 0x80, HIGH above. */
  unsigned char classes[256];
  /* Second bytes that can follow '<' or '[' in an added token. */
  unsigned char opens[2][256];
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
static inline uint64_t load64(const unsigned char *p) {
  uint64_t v;
  memcpy(&v, p, 8);
  return v;
}
/* For one to eight bytes, the bytes read cover every position, so the key and
 * length together identify the bytes exactly. */
static inline uint64_t short_key(const unsigned char *p, int n) {
  if (n >= 4) {
    uint32_t first, last;
    memcpy(&first, p, 4);
    memcpy(&last, p + n - 4, 4);
    return ((uint64_t)first << 32) | last;
  }
  return (unsigned)p[0] | ((unsigned)p[n / 2] << 8) | ((unsigned)p[n - 1] << 16);
}
static inline unsigned short_hash(uint64_t key, int n) {
  return (unsigned)(((key ^ ((uint64_t)n << 56)) * 0x9e3779b97f4a7c15ull) >> 32);
}
static inline unsigned medium_hash(uint64_t head, uint64_t tail, int n) {
  return (unsigned)(((head * 0xc2b2ae3d27d4eb4full) ^ tail ^ (uint64_t)n) * 0x9e3779b97f4a7c15ull >> 32);
}
/* -1 when the 1..16 byte piece is not an ordinary vocabulary token. */
static inline int tekken_find_short(const TekkenTables *table, const unsigned char *s, int n) {
  if (n <= 8) {
    uint64_t key = short_key(s, n);
    for (unsigned at = short_hash(key, n) & table->short_mask;; at = (at + 1) & table->short_mask) {
      const ShortSlot *slot = &table->short_slots[at];
      if (slot->key == key && slot->length == n)
        return slot->id;
      if (!slot->length)
        return -1;
    }
  }
  uint64_t head = load64(s), tail = load64(s + n - 8);
  for (unsigned at = medium_hash(head, tail, n) & table->medium_mask;; at = (at + 1) & table->medium_mask) {
    const MediumSlot *slot = &table->medium_slots[at];
    if (slot->head == head && slot->tail == tail && slot->length == n)
      return slot->id;
    if (!slot->length)
      return -1;
  }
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
  unsigned x = (unsigned)(a - table->special_count), y = (unsigned)(b - table->special_count);
  if ((x | y) < 256)
    return table->byte_ranks[x << 8 | y];
  uint64_t key = (uint64_t)a | (uint64_t)b << 21;
  for (unsigned at = hash_pair(a, b) & table->pair_mask;; at = (at + 1) & table->pair_mask) {
    uint64_t slot = table->pair_slots[at];
    if (!slot)
      return INT_MAX;
    if ((slot & ((1ull << 42) - 1)) == key)
      return (int)(slot >> 42) - 1;
  }
}
void set_page(TekkenTables *table, unsigned int page, const unsigned char *flags);
