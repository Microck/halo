#include "harmony-tables.h"

#include <omp.h>

static unsigned table_mask(int count) {
  unsigned slots = 2;
  while (slots < (unsigned)count * 2u)
    slots *= 2;
  return slots - 1;
}
static int lookup(const HarmonyTables *tables, const unsigned char *s, int n) {
  if (n == 1) return tables->byte_ids[s[0]];
  if (n == 2) return tables->two_byte_ids[((unsigned)s[0] << 8) | s[1]] - 1;
  if (n <= 16) return probe_piece(tables, s, n);
  uint64_t key = word_key(s, n);
  return lookup_key(tables, s, n, key, word_hash(key, n));
}

typedef struct { const unsigned char *p, *end; } Cursor;
static bool is_space(unsigned char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
static void skip_space(Cursor *c) {
  while (c->p < c->end && is_space(*c->p)) ++c->p;
}
static bool consume(Cursor *c, unsigned char byte) {
  skip_space(c);
  if (c->p == c->end || *c->p != byte) return false;
  ++c->p;
  return true;
}
/* Read one literal in the serialized byte-level alphabet. Unsupported JSON
 * escapes or symbol alphabets fall back to the full HF model reader. */
static int read_symbol(const int16_t *byte_alphabet, Cursor *c, unsigned char *out, int capacity) {
  if (!consume(c, '"')) return -1;
  int n = 0;
  while (c->p < c->end) {
    unsigned cp = *c->p++;
    if (cp == '"') return n ? n : -1;
    if (cp == '\\') {
      if (c->p == c->end) return -1;
      cp = *c->p++;
      if (cp != '"' && cp != '\\' && cp != '/') return -1;
    } else if (cp >= 128) {
      if (cp < 194 || cp > 199 || c->p == c->end || (*c->p & 192) != 128) return -1;
      cp = ((cp & 31) << 6) | (*c->p++ & 63);
    }
    if (cp >= 512 || byte_alphabet[cp] < 0 || n >= capacity) return -1;
    out[n++] = (unsigned char)byte_alphabet[cp];
  }
  return -1;
}
/* A decimal JSON integer no larger than limit. */
static bool read_number(Cursor *c, unsigned limit, unsigned *value) {
  skip_space(c);
  if (c->p == c->end || *c->p < '0' || *c->p > '9') return false;
  unsigned v = 0;
  do {
    v = v * 10 + (unsigned)(*c->p++ - '0');
    if (v > limit) return false;
  } while (c->p < c->end && *c->p >= '0' && *c->p <= '9');
  *value = v;
  return true;
}
void release_tables(HarmonyTables *tables) {
  big_free(tables->common_blocks);
  big_free(tables->common_ranks);
  big_free(tables->words);
  big_free(tables->shorts);
  big_free(tables->mediums);
  big_free(tables->pair_index);
  big_free(tables->first_use);
  big_free(tables->merge_outputs);
  free((void *)tables->vocab_bytes);
  free((void *)tables->vocab_offsets);
  big_free(tables);
}

/* Both JSON collections are read in up to `workers` contiguous byte ranges at
 * once. A range other than the first starts at its first plausible entry
 * boundary, which text inside a string can imitate. Each range stops before
 * the entry that would start at or after the next range's start, and records
 * where that entry begins. The ranges are accepted only when each one ends
 * exactly where the next starts (and, for the vocabulary, its IDs continue).
 * Otherwise one thread reads the whole collection from the beginning. */
typedef struct {
  const unsigned char *start, *next;
  int count, bytes, capacity;
  unsigned first;
  bool failed, closed;
  unsigned char *symbols;       /* vocabulary: decoded bytes of this range's entries */
  int32_t *items;               /* vocabulary: lengths; merges: left, right, output triples */
} Range;

/* Whether one whole entry parses at p: `"symbol": id` or `["left", "right"]`. */
static bool entry_at(const int16_t *alphabet, const unsigned char *p, const unsigned char *end, bool vocab) {
  unsigned char scratch[1024];
  unsigned value;
  Cursor c = {p, end};
  if (vocab) return read_symbol(alphabet, &c, scratch, 512) > 0 && consume(&c, ':') && read_number(&c, UINT_MAX / 10, &value);
  return consume(&c, '[') && read_symbol(alphabet, &c, scratch, 512) > 0 && consume(&c, ',') &&
         read_symbol(alphabet, &c, scratch + 512, 512) > 0 && consume(&c, ']');
}

/* The first entry start in [p, end): an opening '"' (vocabulary) or '['
 * (merges) after a ',' that follows a digit or a ']', where one whole entry
 * parses. floor bounds the look back. */
static const unsigned char *find_boundary(const int16_t *alphabet, const unsigned char *floor, const unsigned char *p,
                                          const unsigned char *end, bool vocab) {
  for (; p < end; ++p) {
    if (*p != (vocab ? '"' : '[')) continue;
    const unsigned char *q = p;
    while (q > floor && is_space(q[-1])) --q;
    if (q == floor || q[-1] != ',') continue;
    --q;
    while (q > floor && is_space(q[-1])) --q;
    if (q > floor && (vocab ? (q[-1] >= '0' && q[-1] <= '9') : q[-1] == ']') && entry_at(alphabet, p, end, vocab))
      return p;
  }
  return NULL;
}

/* After an entry: a ',' continues the collection and a `close` ends it. */
static bool advance(Range *r, Cursor *c, unsigned char close) {
  skip_space(c);
  if (c->p < c->end && *c->p == ',') {
    ++c->p;
    skip_space(c);
    return true;
  }
  if (c->p < c->end && *c->p == close) r->closed = true;
  else r->failed = true;
  return false;
}

/* Vocabulary entries `"symbol": id` from r->start, stopping before an entry
 * that starts at or after stop. IDs must be consecutive. */
static void read_vocab_range(const int16_t *alphabet, Range *r, const unsigned char *end, const unsigned char *stop,
                             unsigned total, int max_items) {
  Cursor c = {r->start, end};
  while (c.p < stop) {
    unsigned value;
    int n = r->count < max_items ? read_symbol(alphabet, &c, r->symbols + r->bytes, r->capacity - r->bytes) : -1;
    if (n < 1 || !consume(&c, ':') || !read_number(&c, total - 1, &value) ||
        (r->count ? value != r->first + (unsigned)r->count : (r->first = value, false))) {
      r->failed = true;
      return;
    }
    r->items[r->count++] = n;
    r->bytes += n;
    if (!advance(r, &c, '}')) break;
  }
  r->next = c.p;
}

/* Merge entries `["left", "right"]` from r->start, resolved against the finished vocabulary. */
static void read_merge_range(const HarmonyTables *tables, const int16_t *alphabet, Range *r, const unsigned char *end,
                             const unsigned char *stop, int max_size, int max_items) {
  Cursor c = {r->start, end};
  unsigned char *pair = r->symbols;
  while (c.p < stop) {
    int a = r->count < max_items && consume(&c, '[') ? read_symbol(alphabet, &c, pair, max_size) : -1;
    int b = a < 0 || !consume(&c, ',') ? -1 : read_symbol(alphabet, &c, pair + a, max_size - a);
    if (b < 0 || !consume(&c, ']')) {
      r->failed = true;
      return;
    }
    int32_t *item = r->items + 3 * r->count++;
    item[0] = lookup(tables, pair, a);
    item[1] = lookup(tables, pair + a, b);
    item[2] = a + b <= max_size ? lookup(tables, pair, a + b) : -1;
    if (item[0] < 0 || item[1] < 0 || item[2] < 0) {
      r->failed = true;
      return;
    }
    if (!advance(r, &c, ']')) break;
  }
  r->next = c.p;
}

/* Split [begin, end) into ranges starting at plausible entry boundaries.
 * Returns the number of ranges, at least one. */
static int split(const int16_t *alphabet, Range *ranges, int workers, const unsigned char *begin,
                 const unsigned char *end, bool vocab) {
  const unsigned char *starts[workers];
  #pragma omp parallel for num_threads(workers) schedule(static, 1)
  for (int t = 0; t < workers; ++t) {
    const unsigned char *lo = begin + (size_t)(end - begin) * t / workers;
    const unsigned char *hi = begin + (size_t)(end - begin) * (t + 1) / workers;
    starts[t] = t ? find_boundary(alphabet, begin, lo, hi, vocab) : begin;
  }
  int count = 0;
  for (int t = 0; t < workers; ++t)
    if (starts[t]) ranges[count++].start = starts[t];
  return count;
}

/* Whether the ranges chain into one complete collection that closes in the last. */
static bool stitched(const Range *ranges, int count, bool numbered) {
  unsigned id = 0;
  for (int t = 0; t < count; ++t) {
    const Range *r = &ranges[t];
    if (r->failed || (numbered && r->count && r->first != id)) return false;
    if (t + 1 < count ? r->closed || r->next != ranges[t + 1].start : !r->closed) return false;
    id += (unsigned)r->count;
  }
  return true;
}

static void clear_ranges(Range *ranges, int workers) {
  for (int t = 0; t < workers; ++t) {
    free(ranges[t].symbols);
    free(ranges[t].items);
    memset(&ranges[t], 0, sizeof(ranges[t]));
  }
}

/* Concurrent open-addressed insert: claim the first empty slot with a CAS on its entry. */
#define CLAIM(table, mask, at, id)                                                                              \
  for (int32_t empty = 0; !__atomic_compare_exchange_n(&(table)[at].entry, &empty, (id) + 1, false,             \
                                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED);                     \
       empty = 0)                                                                                               \
    at = (at + 1) & (mask)

static void insert_vocab(HarmonyTables *tables, const unsigned char *s, int length, int id) {
  if (length == 1) tables->byte_ids[s[0]] = id;
  else if (length == 2) tables->two_byte_ids[((unsigned)s[0] << 8) | s[1]] = id + 1;
  else if (length <= 8) {
    uint64_t key = load_short(s, length);
    unsigned at = short_hash(key, length) & tables->short_mask;
    CLAIM(tables->shorts, tables->short_mask, at, id);
    tables->shorts[at].key = key;
    tables->shorts[at].size = length;
  } else if (length <= 16) {
    uint64_t head, tail;
    memcpy(&head, s, 8);
    memcpy(&tail, s + length - 8, 8);
    unsigned at = medium_hash(head, tail, length) & tables->medium_mask;
    CLAIM(tables->mediums, tables->medium_mask, at, id);
    tables->mediums[at].head = head;
    tables->mediums[at].tail = tail;
    tables->mediums[at].size = length;
  } else {
    uint64_t key = word_key(s, length);
    unsigned at = word_hash(key, length) & tables->word_mask;
    CLAIM(tables->words, tables->word_mask, at, id);
    tables->words[at].key = key;
    tables->words[at].size = length;
  }
}

static void atomic_min(int32_t *slot, int32_t value) {
  int32_t seen = __atomic_load_n(slot, __ATOMIC_RELAXED);
  while (value < seen &&
         !__atomic_compare_exchange_n(slot, &seen, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
  }
}

/* Read one collection in parallel ranges, or serially when they do not stitch.
 * Vocabulary ranges hold decoded bytes; merge ranges hold one pair buffer. */
static int read_collection(const HarmonyTables *tables, const int16_t *alphabet, Range *ranges, int workers,
                           const unsigned char *begin, const unsigned char *end, bool vocab, unsigned total,
                           int max_size) {
  for (int pass = 0; pass < 2; ++pass) {
    clear_ranges(ranges, workers);
    int count = pass ? (ranges[0].start = begin, 1) : split(alphabet, ranges, workers, begin, end, vocab);
    bool ok = true;
    #pragma omp parallel for num_threads(count) schedule(static, 1) reduction(&&:ok)
    for (int t = 0; t < count; ++t) {
      Range *r = &ranges[t];
      const unsigned char *stop = t + 1 < count ? ranges[t + 1].start : end;
      size_t span = (size_t)(stop - r->start) + 1024;
      int max_items = (int)(span / (vocab ? 4 : 8));
      r->capacity = vocab ? (int)span : 2 * max_size;
      r->symbols = malloc((size_t)r->capacity + 8);
      r->items = malloc((size_t)max_items * (vocab ? 1 : 3) * sizeof(int32_t));
      if (!r->symbols || !r->items) {
        ok = false;
        continue;
      }
      if (vocab) read_vocab_range(alphabet, r, end, stop, total, max_items);
      else read_merge_range(tables, alphabet, r, end, stop, max_size, max_items);
    }
    if (ok && stitched(ranges, count, vocab)) return count;
  }
  return -1;
}

static int setup(HarmonyTables *tables, const unsigned char *symbols, size_t vocab_size, int total,
                 const unsigned char *merges, size_t length, int workers) {
  if (total < 256 || total > 0x1000000 || length > INT_MAX || vocab_size > INT_MAX || workers < 1) return -1;
  if (workers > 64) workers = 64;
  int16_t alphabet[512];
  int escaped = 256;
  memset(alphabet, 0xff, sizeof(alphabet));
  for (int b = 0; b < 256; b++) {
    int direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    alphabet[direct ? b : escaped++] = b;
  }
  memset(tables->byte_ids, -1, sizeof(tables->byte_ids));
  tables->popcnt = __builtin_cpu_supports("popcnt");
  tables->symbol_bits = 32u - __builtin_clz((unsigned)total - 1);
  tables->short_mask = table_mask(total);
  tables->medium_mask = table_mask(total / 2);
  tables->word_mask = table_mask(total / 16);
  tables->shorts = big_zalloc((tables->short_mask + 1) * sizeof(*tables->shorts));
  tables->mediums = big_zalloc((tables->medium_mask + 1) * sizeof(*tables->mediums));
  tables->words = big_zalloc((tables->word_mask + 1) * sizeof(*tables->words));
  unsigned char *raw = malloc(vocab_size + 8);
  int32_t *ends = malloc((size_t)(total + 1) * sizeof(*ends));
  tables->vocab_bytes = raw;
  tables->vocab_offsets = ends;
  tables->common_blocks = big_zalloc(COMMON_LIMIT * BLOCKS_PER_ROW * sizeof(*tables->common_blocks));
  tables->first_use = big_zalloc((size_t)total * sizeof(*tables->first_use));
  Range *ranges = calloc((size_t)workers, sizeof(*ranges));
  int count, status = -1;
  if (!tables->shorts || !tables->mediums || !tables->words || !raw || !ends || !tables->common_blocks ||
      !tables->first_use || !ranges)
    goto done;

  /* Vocabulary: every ID below `total` appears once, in order, and nothing follows the object. */
  const unsigned char *vend = symbols + vocab_size;
  Cursor vocab = {symbols, vend};
  if (!consume(&vocab, '{')) goto done;
  skip_space(&vocab);
  count = read_collection(tables, alphabet, ranges, workers, vocab.p, vend, true, (unsigned)total, 0);
  if (count < 1) goto done;
  int parsed = 0, held[65], max_size = 0;
  held[0] = 0;
  for (int t = 0; t < count; ++t) {
    parsed += ranges[t].count;
    held[t + 1] = held[t] + ranges[t].bytes;
  }
  Cursor tail = {ranges[count - 1].next, vend};
  if (parsed != total || !consume(&tail, '}')) goto done;
  skip_space(&tail);
  if (tail.p != vend) goto done;
  ends[0] = 0;
  #pragma omp parallel for num_threads(count) schedule(static, 1) reduction(max:max_size)
  for (int t = 0; t < count; ++t) {
    const Range *r = &ranges[t];
    int at = held[t];
    memcpy(raw + at, r->symbols, (size_t)r->bytes);
    for (int k = 0, id = (int)r->first; k < r->count; ++k, ++id) {
      int n = r->items[k];
      if (n > max_size) max_size = n;
      insert_vocab(tables, raw + at, n, id);
      at += n;
      ends[id + 1] = at;
    }
  }
  for (int i = 0; i < 256; ++i)
    if (tables->byte_ids[i] < 0) goto done;

  /* Merges: ranks are positions in the file. */
  const unsigned char *mend = merges + length;
  Cursor outer = {merges, mend};
  if (!consume(&outer, '[')) goto done;
  skip_space(&outer);
  count = read_collection(tables, alphabet, ranges, workers, outer.p, mend, false, 0, max_size);
  if (count < 1) goto done;
  int num_merges = 0;
  for (int t = 0; t < count; ++t) {
    ranges[t].first = (unsigned)num_merges;
    num_merges += ranges[t].count;
  }
  tail = (Cursor){ranges[count - 1].next, mend};
  if (!consume(&tail, ']')) goto done;
  skip_space(&tail);
  if (tail.p != mend || num_merges < 1 || num_merges > 0x1000000) goto done;
  tables->rank_bits = 32u - __builtin_clz((unsigned)num_merges);
  if (2 * tables->symbol_bits + tables->rank_bits > 64) goto done;
  tables->rank_mask = (UINT64_C(1) << tables->rank_bits) - 1;
  tables->pair_mask = table_mask(num_merges);
  tables->pair_index = big_zalloc(((size_t)tables->pair_mask + 1) * sizeof(*tables->pair_index));
  tables->merge_outputs = big_zalloc((size_t)num_merges * sizeof(*tables->merge_outputs));
  if (!tables->pair_index || !tables->merge_outputs) goto done;

  /* Reserve ranks only for existing pairs. One word marks which of the
   * 64 right-hand IDs exist in each block. */
  #pragma omp parallel num_threads(count)
  {
    #pragma omp for schedule(static)
    for (int i = 0; i < total; ++i) tables->first_use[i] = INT_MAX;
    #pragma omp for schedule(static, 1)
    for (int t = 0; t < count; ++t) {
      const Range *r = &ranges[t];
      for (int k = 0; k < r->count; ++k) {
        unsigned left = (unsigned)r->items[3 * k], right = (unsigned)r->items[3 * k + 1], ids = left | right;
        tables->merge_outputs[r->first + k] = r->items[3 * k + 2];
        if (ids >= 256 && ids < COMMON_LIMIT)
          __atomic_fetch_or(&rank_block(tables, left, right)->present, UINT64_C(1) << (right & 63), __ATOMIC_RELAXED);
      }
    }
  }
  unsigned slots = 0;
  for (unsigned i = 0; i < COMMON_LIMIT * BLOCKS_PER_ROW; ++i) {
    tables->common_blocks[i].offset = slots;
    slots += __builtin_popcountll(tables->common_blocks[i].present);
  }
  tables->common_ranks = big_zalloc((slots ? slots : 1) * sizeof(*tables->common_ranks));
  if (!tables->common_ranks) goto done;
  /* A pair that appears twice is rejected like the serial reader did; the
   * CAS that loses sees the other's entry. */
  bool unique = true;
  #pragma omp parallel for num_threads(count) schedule(static, 1) reduction(&&:unique)
  for (int t = 0; t < count; ++t) {
    const Range *r = &ranges[t];
    for (int k = 0; k < r->count; ++k) {
      int left = r->items[3 * k], right = r->items[3 * k + 1], i = (int)r->first + k;
      atomic_min(&tables->first_use[left], i);
      atomic_min(&tables->first_use[right], i);
      if ((left | right) < COMMON_LIMIT) {
        int *rank = (left | right) < 256
                        ? &tables->low_pair_ranks[left][right]
                        : &tables->common_ranks[rank_slot(tables, rank_block(tables, left, right), UINT64_C(1) << (right & 63))];
        int empty = 0;
        if (!__atomic_compare_exchange_n(rank, &empty, i + 1, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
          unique = false;
        continue;
      }
      uint64_t key = ((uint64_t)left << tables->symbol_bits) | (unsigned)right;
      uint64_t entry = (key << tables->rank_bits) | (unsigned)(i + 1);
      unsigned at = hash_pair(left, right) & tables->pair_mask;
      for (uint64_t seen = 0; !__atomic_compare_exchange_n(&tables->pair_index[at], &seen, entry, false,
                                                           __ATOMIC_RELAXED, __ATOMIC_RELAXED);
           seen = 0) {
        if ((seen >> tables->rank_bits) == key) {
          unique = false;
          break;
        }
        at = (at + 1) & tables->pair_mask;
      }
    }
  }
  if (unique) status = 0;
done:
  if (ranges) clear_ranges(ranges, workers);
  free(ranges);
  return status;
}

HarmonyTables *create_tables(const unsigned char *symbols, size_t vocab_size, int total,
                             const unsigned char *merges, size_t length, int workers) {
  HarmonyTables *tables = big_zalloc(sizeof(*tables));
  if (tables && setup(tables, symbols, vocab_size, total, merges, length, workers)) {
    release_tables(tables);
    return NULL;
  }
  return tables;
}
