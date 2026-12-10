#define _DEFAULT_SOURCE
/* Read the two large tables directly into packed string buffers. Metadata
 * stays with the JSON parser. Unsupported spellings or table layouts use HF. */
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef struct {
  unsigned char *text;
  int32_t *offsets;
  int count, capacity, bytes, end;
} Strings;

static void whitespace(const unsigned char **p, const unsigned char *end) {
  while (*p < end && (**p == ' ' || **p == '\n' || **p == '\t' || **p == '\r')) ++*p;
}

static int take(const unsigned char **p, const unsigned char *end, unsigned char c) {
  whitespace(p, end);
  if (*p == end || **p != c) return 0;
  ++*p;
  return 1;
}

static int string(const unsigned char **p, const unsigned char *end, Strings *s) {
  if (!take(p, end, '"')) return 0;
  if (s->count + 1 == s->capacity) {
    if (s->capacity > INT_MAX / 2) return 0;
    int capacity = s->capacity * 2;
    int32_t *offsets = realloc(s->offsets, (size_t)capacity * sizeof(*offsets));
    if (!offsets) return 0;
    s->offsets = offsets;
    s->capacity = capacity;
  }
  while (*p < end) {
    unsigned char c = *(*p)++;
    if (c == '"') {
      s->offsets[++s->count] = s->bytes;
      return 1;
    }
    if (c == '\\') {
      if (*p == end) return 0;
      c = *(*p)++;
      if (c != '"' && c != '\\' && c != '/') return 0;
    }
    if (c < 32) return 0;
    s->text[s->bytes++] = c;
  }
  return 0;
}

static int id(const unsigned char **p, const unsigned char *end, int expected) {
  whitespace(p, end);
  if (*p == end || **p < '0' || **p > '9') return 0;
  const unsigned char *start = *p;
  int value = 0;
  do {
    if (value > (INT_MAX - 9) / 10) return 0;
    value = 10 * value + *(*p)++ - '0';
  } while (*p < end && **p >= '0' && **p <= '9');
  return value == expected && (*start != '0' || *p == start + 1);
}

int read_strings(const unsigned char *raw, int size, int start, int merges, Strings *s) {
  if (!raw || !s || start < 0 || start >= size) return 0;
  const unsigned char *p = raw + start, *end = raw + size;
  s->capacity = 1024;
  s->offsets = malloc(s->capacity * sizeof(*s->offsets));
  s->text = malloc((size_t)(size-start));
  if (!s->offsets || !s->text || !take(&p, end, merges ? '[' : '{')) return 0;
  s->offsets[0] = 0;
  if (take(&p, end, merges ? ']' : '}')) {
    s->end = (int)(p - raw);
    return 1;
  }
  do {
    if (merges && !take(&p, end, '[')) return 0;
    if (!string(&p, end, s) || !take(&p, end, merges ? ',' : ':')) return 0;
    if (merges) {
      if (!string(&p, end, s) || !take(&p, end, ']')) return 0;
    } else if (!id(&p, end, s->count-1)) return 0;
  } while (take(&p, end, ','));
  if (!take(&p, end, merges ? ']' : '}')) return 0;
  s->end = (int)(p-raw);
  return 1;
}

void release_strings(Strings *s) {
  if (!s) return;
  free(s->offsets);
  free(s->text);
  memset(s, 0, sizeof(*s));
}

#include "tekken-bpe.h"
static unsigned table_mask(int count) {
  unsigned slots = 2;
  while (slots < (unsigned)count * 2u)
    slots *= 2;
  return slots - 1;
}
static int decode_symbols(const int16_t *byte_alphabet, const unsigned char *symbols, int length,
                          unsigned char *out) {
  int n = 0;
  for (int i = 0; i < length;) {
    unsigned code = symbols[i++];
    if (code >= 128) {
      if (code < 194 || code > 199 || i >= length || (symbols[i] & 192) != 128)
        return -1;
      code = ((code & 31) << 6) | (symbols[i++] & 63);
    }
    if (code >= 512 || byte_alphabet[code] < 0)
      return -1;
    out[n++] = (unsigned char)byte_alphabet[code];
  }
  return n;
}
static int tekken_rank_of_slots(const TekkenTables *table, int a, int b) {
  uint64_t key = (uint64_t)a | (uint64_t)b << 21;
  for (unsigned at = hash_pair(a, b) & table->pair_mask;; at = (at + 1) & table->pair_mask) {
    uint64_t slot = table->pair_slots[at];
    if (!slot)
      return INT_MAX;
    if ((slot & ((1ull << 42) - 1)) == key)
      return (int)(slot >> 42) - 1;
  }
}
enum { MERGE_THREADS = 8 };
typedef struct {
  TekkenTables *table;
  const int16_t *byte_alphabet;
  const unsigned char *parts;
  const int32_t *part_offsets;
  int32_t *merge_data;
  int max_size, begin, end, status;
} MergeJob;
static void *resolve_merges(void *argument) {
  MergeJob *job = argument;
  TekkenTables *table = job->table;
  int first = table->special_count;
  unsigned char *pair = malloc(job->max_size ? job->max_size : 1);
  if (!pair) {
    job->status = -1;
    return NULL;
  }
  int i = job->begin;
  for (; i < job->end; i++) {
    int p = 2 * i;
    int a = decode_symbols(job->byte_alphabet, job->parts + job->part_offsets[p],
                           job->part_offsets[p + 1] - job->part_offsets[p], pair);
    int b = a < 0 ? -1 : decode_symbols(job->byte_alphabet, job->parts + job->part_offsets[p + 1],
                                        job->part_offsets[p + 2] - job->part_offsets[p + 1], pair + a);
    if (b < 0)
      break;
    int left = tekken_lookup(table, pair, a, hash_bytes(pair, a));
    int right = tekken_lookup(table, pair + a, b, hash_bytes(pair + a, b));
    int merged = tekken_lookup(table, pair, a + b, hash_bytes(pair, a + b));
    if (left < first || right < first || merged < first)
      break;
    job->merge_data[3 * i] = left;
    job->merge_data[3 * i + 1] = right;
    job->merge_data[3 * i + 2] = merged;
    uint64_t key = (uint64_t)left | (uint64_t)right << 21, seen = 0;
    unsigned at = hash_pair(left, right) & table->pair_mask;
    while (!__atomic_compare_exchange_n(&table->pair_slots[at], &seen, key | (uint64_t)(i + 1) << 42, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      if ((seen & ((1ull << 42) - 1)) == key)
        break;
      seen = 0;
      at = (at + 1) & table->pair_mask;
    }
    if (seen)
      break;
  }
  job->status = i == job->end ? 0 : -1;
  free(pair);
  return NULL;
}
/* The shared piece table is 128 MiB of address space that a launch touches only
 * where pieces land, so it comes from an anonymous mapping (zero pages, faulted in
 * on first write) on 2 MiB boundaries with transparent huge pages requested. A
 * header before the returned block records the mapping for shared_free. */
static void *shared_zalloc(size_t bytes) {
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
static void shared_free(void *p) {
  if (!p) return;
  size_t *header = (size_t *)((unsigned char *)p - 64);
  munmap((void *)(uintptr_t)header[0], header[1]);
}
void release_tables(TekkenTables *table) {
  shared_free(table->shared);
  free(table->short_slots);
  free(table->medium_slots);
  free(table->words);
  free(table->pair_slots);
  free(table->byte_ranks);
  free((void *)table->pairs);
  free((void *)table->vocab_bytes);
  free((void *)table->vocab_offsets);
  free(table);
}
/* Ordinary tokens of up to 16 bytes, keyed by their bytes. */
static int build_short_tables(TekkenTables *table, int first, int total) {
  table->short_mask = (1u << 18) - 1;
  table->medium_mask = (1u << 16) - 1;
  table->short_slots = calloc(table->short_mask + 1, sizeof(ShortSlot));
  table->medium_slots = calloc(table->medium_mask + 1, sizeof(MediumSlot));
  if (!table->short_slots || !table->medium_slots)
    return -1;
  int shorts = 0, mediums = 0;
  for (int id = first; id < total; id++) {
    const unsigned char *s = table->vocab_bytes + table->vocab_offsets[id];
    int n = table->vocab_offsets[id + 1] - table->vocab_offsets[id];
    if (n <= 8) {
      if (++shorts > (int)(table->short_mask / 2))
        return -1;
      uint64_t key = short_key(s, n);
      unsigned at = short_hash(key, n) & table->short_mask;
      while (table->short_slots[at].length)
        at = (at + 1) & table->short_mask;
      table->short_slots[at] = (ShortSlot){key, id, n};
    } else if (n <= 16) {
      if (++mediums > (int)(table->medium_mask / 2))
        return -1;
      uint64_t head = load64(s), tail = load64(s + n - 8);
      unsigned at = medium_hash(head, tail, n) & table->medium_mask;
      while (table->medium_slots[at].length)
        at = (at + 1) & table->medium_mask;
      table->medium_slots[at] = (MediumSlot){head, tail, id, n};
    }
  }
  return 0;
}
static int setup(TekkenTables *table, const unsigned char *symbols, const int32_t *offsets, int total,
          int first, const unsigned char *parts, const int32_t *part_offsets,
          int num_merges) {
  if (!symbols || !offsets || first < 0 || total < 256 ||
      first > total - 256 || total > 0x200000 || num_merges < 0 ||
      num_merges > 0x3ffffe)
    return -1;
  if (offsets[0] != 0 || (num_merges && (!parts || !part_offsets)))
    return -1;
  for (int i = 0; i < total; ++i)
    if (offsets[i + 1] <= offsets[i])
      return -1;
  if (num_merges) {
    if (part_offsets[0] != 0)
      return -1;
    for (int i = 0; i < 2 * num_merges; ++i)
      if (part_offsets[i + 1] <= part_offsets[i])
        return -1;
  }
  unsigned char *raw = malloc(offsets[total]);
  int32_t *ends = malloc((size_t)(total + 1) * sizeof(*ends));
  int32_t *merge_data = malloc((size_t)(num_merges ? num_merges : 1) * 3 * sizeof(*merge_data));
  table->vocab_bytes = raw;
  table->vocab_offsets = ends;
  table->pairs = merge_data;
  table->special_count = first;
  table->word_mask = table_mask(total);
  table->pair_mask = table_mask(num_merges);
  table->words = calloc(table->word_mask + 1, sizeof(*table->words));
  table->pair_slots = calloc(table->pair_mask + 1, sizeof(*table->pair_slots));
  table->byte_ranks = malloc(65536 * sizeof(*table->byte_ranks));
  if (!table->words || !table->pair_slots || !table->byte_ranks || !raw || !ends || !merge_data)
    return -1;
  int16_t byte_alphabet[512];
  int escaped = 256;
  memset(byte_alphabet, 0xff, sizeof(byte_alphabet));
  for (int b = 0; b < 256; b++) {
    int direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    byte_alphabet[direct ? b : escaped++] = b;
  }
  int held = 0;
  ends[0] = 0;
  for (int id = 0; id < total; id++) {
    int length = offsets[id + 1] - offsets[id];
    const unsigned char *text = symbols + offsets[id];
    if (id < first) {
      memcpy(raw + held, text, length);
      if (length > 1 && (text[0] == '<' || text[0] == '['))
        table->opens[text[0] == '['][text[1]] = 1;
      if (length > table->longest_special)
        table->longest_special = length;
    } else {
      length = decode_symbols(byte_alphabet, text, length, raw + held);
      if (length < 1)
        return -1;
    }
    if (id >= first && id < first + 256 &&
        (length != 1 || raw[held] != id - first))
      return -1;
    unsigned at = hash_bytes(raw + held, length) & table->word_mask;
    while (table->words[at]) {
      int previous = table->words[at] - 1;
      if (ends[previous + 1] - ends[previous] == length &&
          !memcmp(raw + ends[previous], raw + held, length))
        return -1;
      at = (at + 1) & table->word_mask;
    }
    table->words[at] = id + 1;
    held += length;
    ends[id + 1] = held;
  }
  /* Merges resolve in parallel: every lookup reads the finished vocabulary,
   * each merge writes only its own row, and pair slots are claimed with a
   * compare-and-swap, so a slot's final position may vary but its content
   * cannot. A duplicate pair fails the build as in a serial pass. */
  int max_size = 0;
  for (int i = 0; i < num_merges; i++) {
    int size = part_offsets[2 * i + 2] - part_offsets[2 * i];
    if (size > max_size)
      max_size = size;
  }
  MergeJob jobs[MERGE_THREADS];
  pthread_t threads[MERGE_THREADS];
  int workers = num_merges / 8192 + 1, started = 0, failed = 0;
  if (workers > MERGE_THREADS)
    workers = MERGE_THREADS;
  for (int w = 0; w < workers; w++)
    jobs[w] = (MergeJob){table, byte_alphabet, parts, part_offsets, merge_data, max_size,
                         (int)((long long)num_merges * w / workers), (int)((long long)num_merges * (w + 1) / workers), -1};
  for (int w = 0; w < workers; w++)
    if (pthread_create(&threads[w], NULL, resolve_merges, &jobs[w]) == 0)
      started |= 1 << w;
  /* The whole-token tables need only the vocabulary; build them meanwhile.
   * A worker that could not start runs here afterwards. */
  int shorts_failed = build_short_tables(table, first, total);
  for (int w = 0; w < workers; w++)
    if (!(started & (1 << w)))
      resolve_merges(&jobs[w]);
  for (int w = 0; w < workers; w++) {
    if (started & (1 << w))
      pthread_join(threads[w], NULL);
    failed |= jobs[w].status;
  }
  if (failed || shorts_failed)
    return -1;
  for (int x = 0; x < 256; x++)
    for (int y = 0; y < 256; y++)
      table->byte_ranks[x << 8 | y] = tekken_rank_of_slots(table, first + x, first + y);
  return 0;
}

TekkenTables *build_tables(const unsigned char *symbols, const int32_t *offsets, int total,
                           int first, const unsigned char *parts, const int32_t *part_offsets,
                           int num_merges) {
  TekkenTables *table = calloc(1, sizeof(*table));
  if (table && !(table->shared = shared_zalloc(((size_t)1 << SHARED_BITS) * sizeof(SharedPiece)))) {
    release_tables(table);
    return NULL;
  }
  if (table && setup(table, symbols, offsets, total, first, parts, part_offsets, num_merges)) {
    release_tables(table);
    return NULL;
  }
  return table;
}
