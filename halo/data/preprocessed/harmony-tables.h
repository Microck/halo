#define _DEFAULT_SOURCE
#include <limits.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* Zeroed memory for a large, randomly probed table. The mapping is aligned to
 * 2 MiB and advised for transparent huge pages, so on hosts whose THP mode is
 * "madvise" each probe does not also miss the TLB. Without THP it behaves like
 * calloc. A 64-byte header records the mapping for big_free. */
static inline void *big_zalloc(size_t bytes) {
  const size_t huge = (size_t)2 << 20;
  size_t size = bytes + 64 + huge;
  unsigned char *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED) return NULL;
  unsigned char *base = (unsigned char *)(((uintptr_t)map + huge - 1) & ~(uintptr_t)(huge - 1));
  madvise(base, size - (size_t)(base - map), MADV_HUGEPAGE);
  ((size_t *)base)[0] = (size_t)(uintptr_t)map;
  ((size_t *)base)[1] = size;
  return base + 64;
}
static inline void big_free(void *p) {
  if (!p) return;
  size_t *header = (size_t *)((unsigned char *)p - 64);
  munmap((void *)(uintptr_t)header[0], header[1]);
}

enum { COMMON_LIMIT = 2048, BLOCKS_PER_ROW = COMMON_LIMIT / 64 };
typedef struct { uint64_t present; unsigned offset; } RankBlock;
typedef struct { uint64_t key; int32_t size, entry; } WordSlot;
/* Whole-piece vocabulary probes for 3-16 byte pieces carry their bytes inline,
 * so a hit costs one slot read. entry is the token ID plus one; zero is empty. */
typedef struct { uint64_t key; int32_t size, entry; } ShortSlot;
typedef struct { uint64_t head, tail; int32_t size, entry; int32_t pad[2]; } MediumSlot;
typedef struct {
  const unsigned char *text;
  int size, id;
} Marker;
/* One write-once BPE result shared by every worker of a launch. A worker claims an
 * empty slot (state 0 to 1), fills it and publishes it with release order (state 2);
 * state 3 marks a claimed slot whose result does not fit. */
enum { SHARED_BITS = 21, SHARED_BYTES = 22, SHARED_IDS = 8, SHARED_PROBES = 4 };
typedef struct {
  _Atomic uint32_t state;
  unsigned char length, count, bytes[SHARED_BYTES];
  int32_t ids[SHARED_IDS];
} __attribute__((aligned(64))) SharedPiece;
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
  ShortSlot *shorts;
  MediumSlot *mediums;
  unsigned short_mask, medium_mask;
  unsigned word_mask, pair_mask;
  RankBlock *common_blocks;
  int *common_ranks;
  SharedPiece *shared;
  bool popcnt;
  int byte_ids[256], two_byte_ids[65536], low_pair_ranks[256][256];
} HarmonyTables;


static RankBlock *rank_block(const HarmonyTables *tables, unsigned left, unsigned right) {
  return &tables->common_blocks[left * BLOCKS_PER_ROW + (right >> 6)];
}
/* Baseline x86-64 has no POPCNT instruction, so __builtin_popcountll calls a
 * libgcc routine. Hosts that report POPCNT run the instruction instead. */
static inline unsigned count_bits(const HarmonyTables *tables, uint64_t x) {
  if (tables->popcnt) {
    uint64_t n;
    __asm__("popcnt %1, %0" : "=r"(n) : "r"(x) : "cc");
    return (unsigned)n;
  }
  return (unsigned)__builtin_popcountll(x);
}
static unsigned rank_slot(const HarmonyTables *tables, const RankBlock *block, uint64_t bit) {
  return block->offset + count_bits(tables, block->present & (bit - 1));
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
/* Little-endian bytes of a piece of at most eight bytes, zero-extended. A load
 * that stays inside one 4 KiB page cannot fault, so reading past the piece is safe. */
static inline uint64_t load_short(const unsigned char *p, int n) {
  uint64_t v = 0;
  if (((uintptr_t)p & 4095) <= 4096 - 8) {
    memcpy(&v, p, 8);
    return n == 8 ? v : v & ((UINT64_C(1) << (8 * n)) - 1);
  }
  memcpy(&v, p, n);
  return v;
}
static inline unsigned short_hash(uint64_t key, int n) {
  key = (key ^ ((uint64_t)n << 59)) * UINT64_C(0x9e3779b97f4a7c15);
  return (unsigned)(key >> 40);
}
static inline unsigned medium_hash(uint64_t head, uint64_t tail, int n) {
  uint64_t key = (head * UINT64_C(0xbf58476d1ce4e5b9)) ^ (tail + (uint64_t)n);
  key *= UINT64_C(0x9e3779b97f4a7c15);
  return (unsigned)(key >> 40);
}
/* The token ID of a 3-16 byte piece, or -1 when the vocabulary lacks it. */
static inline int probe_piece(const HarmonyTables *tables, const unsigned char *p, int n) {
  if (n <= 8) {
    uint64_t key = load_short(p, n);
    unsigned at = short_hash(key, n) & tables->short_mask;
    for (;;) {
      const ShortSlot *slot = &tables->shorts[at];
      if (!slot->entry) return -1;
      if (slot->key == key && slot->size == n) return slot->entry - 1;
      at = (at + 1) & tables->short_mask;
    }
  }
  uint64_t head, tail;
  memcpy(&head, p, 8);
  memcpy(&tail, p + n - 8, 8);
  unsigned at = medium_hash(head, tail, n) & tables->medium_mask;
  for (;;) {
    const MediumSlot *slot = &tables->mediums[at];
    if (!slot->entry) return -1;
    if (slot->head == head && slot->tail == tail && slot->size == n) return slot->entry - 1;
    at = (at + 1) & tables->medium_mask;
  }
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
