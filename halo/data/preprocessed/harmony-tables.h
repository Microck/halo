#include <limits.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum { COMMON_LIMIT = 2048, BLOCKS_PER_ROW = COMMON_LIMIT / 64 };
typedef struct { uint64_t present; unsigned offset; } RankBlock;
typedef struct { uint64_t key; int32_t size, entry; } WordSlot;
typedef struct {
  const unsigned char *text;
  int size, id;
} Marker;
typedef struct {
  const Marker *markers;
  int num_markers;
  unsigned char pages[0x110000], folds[0x110000];
  _Atomic bool ready[0x1100];
  const unsigned char *vocab_bytes;
  const int32_t *vocab_offsets;
  int32_t *merge_outputs;
  uint64_t *pair_index;
  unsigned symbol_bits, rank_bits;
  uint64_t rank_mask;
  WordSlot *words;
  int32_t *first_use;
  unsigned word_mask, pair_mask;
  RankBlock *common_blocks;
  int *common_ranks;
  int byte_ids[256], two_byte_ids[65536], low_pair_ranks[256][256];
} HarmonyTables;


static RankBlock *rank_block(const HarmonyTables *tables, unsigned left, unsigned right) {
  return &tables->common_blocks[left * BLOCKS_PER_ROW + (right >> 6)];
}
static unsigned rank_slot(const RankBlock *block, uint64_t bit) {
  return block->offset + __builtin_popcountll(block->present & (bit - 1));
}
/* The first and last four bytes identify any piece up to eight bytes
 * exactly once its size is known. Longer equal-key pieces are compared. */
static uint64_t word_key(const unsigned char *p, int n) {
  if (n >= 4) {
    uint32_t first, last;
    memcpy(&first, p, 4);
    memcpy(&last, p + n - 4, 4);
    return ((uint64_t)first << 32) | last;
  }
  return n ? (unsigned)p[0] | ((unsigned)p[n/2] << 8) | ((unsigned)p[n-1] << 16) : 0;
}
static unsigned word_hash(uint64_t key, int n) {
  key ^= (uint64_t)n * UINT64_C(0x9e3779b97f4a7c15);
  key ^= key >> 29;
  key *= UINT64_C(0xbf58476d1ce4e5b9);
  return (unsigned)(key >> 32);
}
static unsigned hash_pair(unsigned a, unsigned b) {
  unsigned h = a * 0x9e3779b1u + b * 0x85ebca77u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  return h ^ (h >> 15);
}
static int lookup_key(const HarmonyTables *tables, const unsigned char *s, int n, uint64_t key, unsigned hash) {
  unsigned at = hash & tables->word_mask;
  while (tables->words[at].entry) {
    int id = tables->words[at].entry - 1;
    if (tables->words[at].key == key && tables->words[at].size == n &&
        (n <= 8 || !memcmp(s, tables->vocab_bytes + tables->vocab_offsets[id], n)))
      return id;
    at = (at + 1) & tables->word_mask;
  }
  return -1;
}
