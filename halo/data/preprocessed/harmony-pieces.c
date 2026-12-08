#include "harmony-tables.h"

void attach_tables(const HarmonyTables *source) { tables = *source; }

static int rank_of(int a, int b) {
  if ((a | b) < 256) {
    int rank = tables.low_pair_ranks[a][b];
    return rank ? rank - 1 : INT_MAX;
  }
  if ((a | b) < 1024) {
    int rank = tables.common_pair_ranks[a][b];
    return rank ? rank - 1 : INT_MAX;
  }
  /* The complete pair and its rank fit in one word for this vocabulary.
   * Probing never needs a second random read to identify a collision. */
  uint64_t key = ((uint64_t)a << tables.symbol_bits) | (unsigned)b;
  unsigned at = hash_pair(a, b) & tables.pair_mask;
  while (tables.pair_index[at]) {
    uint64_t entry = tables.pair_index[at];
    if ((entry >> tables.rank_bits) == key)
      return (int)(entry & tables.rank_mask) - 1;
    at = (at + 1) & tables.pair_mask;
  }
  return INT_MAX;
}
/* Merging one pair changes at most two neighboring ranks. Most BPE
 * pieces fit in a small stack buffer, including words absent from the vocab. */
static int merge_short(int *ids, int count) {
  int ranks[256];
  for (int i = 1; i < count; ++i) ranks[i-1] = rank_of(ids[i-1], ids[i]);
  while (count > 1) {
    int best = INT_MAX, at = 0;
    for (int i = 0; i < count-1; ++i) {
      if (ranks[i] < best) { best = ranks[i]; at = i; }
    }
    if (best == INT_MAX) break;
    ids[at] = tables.merge_outputs[best];
    --count;
    size_t tail = (size_t)(count-at-1) * sizeof(int);
    memmove(ids+at+1, ids+at+2, tail);
    memmove(ranks+at, ranks+at+1, tail);
    if (at) ranks[at-1] = rank_of(ids[at-1], ids[at]);
    if (at+1 < count) ranks[at] = rank_of(ids[at], ids[at+1]);
  }
  return count;
}
/* Each thread has a bounded cache; hash collisions evict entries, never stand
 * in for byte equality. */
typedef struct {
  uint64_t key;
  int id;
  unsigned char length, count;
} Cached;
typedef struct { unsigned char bytes[22]; int ids[8]; } CachedTail;
/* Most hits are short single tokens. A compact header keeps their verified
 * key and ID together; only longer keys or multi-token results need the tail. */
static _Thread_local Cached cache[16384];
static _Thread_local CachedTail tails[16384];
/* A published decomposition stays immutable until this tokenizer is released.
 * Different workers can reuse it without serializing unrelated words. */
typedef struct {
  _Atomic unsigned char state;
  unsigned char length, count, bytes[22];
  int ids[8];
} Decomposition;
static Decomposition decompositions[131072];

__attribute__((visibility("hidden"))) int emit(const unsigned char *text, int n, int *output) {
  if (n == 1) {
    output[0] = tables.byte_ids[text[0]];
    return 1;
  }
  if (n == 2) {
    int word = tables.two_byte_ids[((unsigned)text[0] << 8) | text[1]];
    if (word) {
      output[0] = word - 1;
      return 1;
    }
    output[0] = tables.byte_ids[text[0]];
    output[1] = tables.byte_ids[text[1]];
    return 2;
  }

  uint64_t key = word_key(text, n);
  unsigned h = word_hash(key, n);
  unsigned slot = h & 16383;
  Cached *entry = &cache[slot];
  CachedTail *tail = &tails[slot];
  if (entry->length == n && entry->key == key && (n <= 8 || (n <= 22 && !memcmp(tail->bytes, text, n)))) {
    if (entry->count == 1) output[0] = entry->id;
    else memcpy(output, tail->ids, entry->count * sizeof(int));
    return entry->count;
  }
  int word = lookup_key(text, n, key, h), count;
  Decomposition *saved = &decompositions[h & 131071];
  if (word >= 0) {
    output[0] = word;
    count = 1;
  } else if (n <= 22 && atomic_load_explicit(&saved->state, memory_order_acquire) == 2 &&
             saved->length == n && !memcmp(saved->bytes, text, n)) {
    count = saved->count;
    memcpy(output, saved->ids, count * sizeof(int));
  } else {
    count = n;
    for (int i = 0; i < n; i++)
      output[i] = tables.byte_ids[text[i]];
    if (n <= 256) count = merge_short(output, count);
    while (n > 256 && count > 1) {
      int best = INT_MAX, index = -1;
      for (int i = 1; i < count; i++) {
        int rank = rank_of(output[i - 1], output[i]);
        if (rank < best) {
          best = rank;
          index = i;
        }
      }
      if (index < 0)
        break;
      int merged = tables.merge_outputs[best];
      if (tables.first_use[merged] > best) {
        /* The first rank consuming the new token makes newly formed pairs
         * strictly later than this rank. Merge equal-ranked pairs left to right. */
        int left = output[index - 1], right = output[index];
        int write = index - 1;
        for (int read = write; read < count;) {
          if (read + 1 < count && output[read] == left && output[read + 1] == right) {
            output[write++] = merged;
            read += 2;
          } else {
            output[write++] = output[read++];
          }
        }
        count = write;
      } else {
        output[index - 1] = merged;
        memmove(output + index, output + index + 1, (--count - index) * sizeof(int));
      }
    }
    if (n <= 22 && count <= 8 && !atomic_load_explicit(&saved->state, memory_order_relaxed)) {
      unsigned char empty = 0;
      if (atomic_compare_exchange_strong_explicit(&saved->state, &empty, 1, memory_order_relaxed, memory_order_relaxed)) {
        saved->length = n;
        saved->count = count;
        memcpy(saved->bytes, text, n);
        memcpy(saved->ids, output, count * sizeof(int));
        atomic_store_explicit(&saved->state, 2, memory_order_release);
      }
    }
  }
  if (n <= 22 && count <= 8) {
    entry->key = key;
    entry->length = n;
    entry->count = count;
    if (n > 8) memcpy(tail->bytes, text, n);
    if (count == 1) entry->id = output[0];
    else memcpy(tail->ids, output, count * sizeof(int));
  }
  return count;
}
