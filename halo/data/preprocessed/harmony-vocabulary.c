#include "harmony-tables.h"

static unsigned table_mask(int count) {
  unsigned slots = 2;
  while (slots < (unsigned)count * 2u)
    slots *= 2;
  return slots - 1;
}
static int lookup(const HarmonyTables *tables, const unsigned char *s, int n) {
  if (n == 1) return tables->byte_ids[s[0]];
  if (n == 2) return tables->two_byte_ids[((unsigned)s[0] << 8) | s[1]] - 1;
  uint64_t key = word_key(s, n);
  return lookup_key(tables, s, n, key, word_hash(key, n));
}

typedef struct { const unsigned char *p, *end; } Cursor;
static bool consume(Cursor *c, unsigned char byte) {
  while (c->p < c->end && (*c->p == ' ' || *c->p == '\n' || *c->p == '\r' || *c->p == '\t')) ++c->p;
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
void release_tables(HarmonyTables *tables) {
  free(tables->common_blocks);
  free(tables->common_ranks);
  free(tables->words);
  free(tables->pair_index);
  free(tables->first_use);
  free(tables->merge_outputs);
  free((void *)tables->vocab_bytes);
  free((void *)tables->vocab_offsets);
  free(tables);
}
static int setup(HarmonyTables *tables, const unsigned char *symbols, size_t vocab_size, int total,
          const unsigned char *merges, size_t length, int workers) {
  if (total < 256 || total > 0x1000000 || length > INT_MAX || vocab_size > INT_MAX) return -1;
  /* Brackets inside strings can overestimate the capacity, never the number
   * of parsed pairs. Actual ranks follow the validated order in the array. */
  int num_merges = 0;
  for (size_t i = 0; i < length; ++i) num_merges += merges[i] == '[';
  if (num_merges < 1 || num_merges > 0x1000000) return -1;
  tables->symbol_bits = 32u - __builtin_clz((unsigned)total - 1);
  tables->rank_bits = num_merges ? 32u - __builtin_clz((unsigned)num_merges) : 1;
  if (2 * tables->symbol_bits + tables->rank_bits > 64) return -1;
  tables->rank_mask = (UINT64_C(1) << tables->rank_bits) - 1;
  unsigned char *raw = malloc(vocab_size);
  int32_t *ends = malloc((size_t)(total + 1) * sizeof(*ends));
  tables->merge_outputs = malloc((size_t)num_merges * sizeof(*tables->merge_outputs));
  tables->vocab_bytes = raw;
  tables->vocab_offsets = ends;
  memset(tables->byte_ids, -1, sizeof(tables->byte_ids));
  tables->word_mask = table_mask(total);
  tables->pair_mask = table_mask(num_merges);
  tables->common_blocks = calloc(COMMON_LIMIT * BLOCKS_PER_ROW, sizeof(*tables->common_blocks));
  tables->words = calloc(tables->word_mask + 1, sizeof(*tables->words));
  tables->pair_index = calloc(tables->pair_mask + 1, sizeof(*tables->pair_index));
  tables->first_use = malloc((size_t)total * sizeof(*tables->first_use));
  if (!tables->common_blocks || !tables->words || !tables->pair_index || !tables->first_use || !raw || !ends || !tables->merge_outputs)
    return -1;
  int16_t byte_alphabet[512];
  int escaped = 256;
  memset(byte_alphabet, 0xff, sizeof(byte_alphabet));
  for (int b = 0; b < 256; b++) {
    int direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    byte_alphabet[direct ? b : escaped++] = b;
  }
  int held = 0, max_size = 0;
  Cursor vocab = {symbols, symbols + vocab_size};
  if (!consume(&vocab, '{')) return -1;
  ends[0] = 0;
  for (int id = 0; id < total; id++) {
    if (id && !consume(&vocab, ',')) return -1;
    int length = read_symbol(byte_alphabet, &vocab, raw + held, (int)vocab_size - held);
    if (length < 1 || !consume(&vocab, ':')) return -1;
    while (vocab.p < vocab.end && *vocab.p <= ' ') ++vocab.p;
    unsigned value = 0;
    if (vocab.p == vocab.end || *vocab.p < '0' || *vocab.p > '9') return -1;
    do {
      value = value * 10 + (*vocab.p++ - '0');
      if (value > (unsigned)id) return -1;
    } while (vocab.p < vocab.end && *vocab.p >= '0' && *vocab.p <= '9');
    if (value != (unsigned)id) return -1;
    if (length > max_size) max_size = length;
    if (length == 1) tables->byte_ids[raw[held]] = id;
    if (length == 2) tables->two_byte_ids[((unsigned)raw[held] << 8) | raw[held+1]] = id + 1;
    if (length > 2) {
      uint64_t key = word_key(raw + held, length);
      unsigned hash = word_hash(key, length);
      unsigned at = hash & tables->word_mask;
      while (tables->words[at].entry)
        at = (at + 1) & tables->word_mask;
      tables->words[at] = (WordSlot){key, length, id + 1};
    }
    held += length;
    ends[id + 1] = held;
  }
  if (!consume(&vocab, '}') || vocab.p != vocab.end) return -1;
  for (int i = 0; i < 256; ++i) if (tables->byte_ids[i] < 0) return -1;
  /* Locate pair boundaries once. Each worker decodes a disjoint list of
   * pairs against the immutable vocabulary. Index their ranks in file order. */
  typedef struct { int offset, left, right; } Merge;
  Merge *items = malloc((size_t)num_merges * sizeof(*items));
  if (!items) return -1;
  int count = 0, depth = 0;
  bool quoted = false;
  for (int i = 0; i < (int)length; ++i) {
    unsigned char ch = merges[i];
    if (quoted) {
      if (ch == 92) ++i;
      else if (ch == '"') quoted = false;
    } else if (ch == '"') quoted = true;
    else if (ch == '[') {
      if (depth++ == 1) items[count++].offset = i;
    } else if (ch == ']') --depth;
  }
  if (quoted || depth || !count) goto invalid;
  Cursor outer = {merges, merges + items[0].offset};
  if (!consume(&outer, '[')) goto invalid;
  while (outer.p < outer.end && *outer.p <= ' ') ++outer.p;
  if (outer.p != outer.end) goto invalid;
  int failed = 0;
  #pragma omp parallel num_threads(workers) reduction(|:failed)
  {
    unsigned char *pair = malloc(max_size);
    #pragma omp for schedule(static)
    for (int i = 0; i < count; ++i) {
      Cursor c = {merges + items[i].offset, merges + (i+1 < count ? items[i+1].offset : length)};
      if (!pair || !consume(&c, '[')) { failed = 1; continue; }
      int a = read_symbol(byte_alphabet, &c, pair, max_size);
      if (a < 0 || !consume(&c, ',')) { failed = 1; continue; }
      int b = read_symbol(byte_alphabet, &c, pair + a, max_size - a);
      if (b < 0 || !consume(&c, ']') || !consume(&c, i+1 < count ? ',' : ']')) { failed = 1; continue; }
      while (c.p < c.end && *c.p <= ' ') ++c.p;
      if (c.p != c.end) { failed = 1; continue; }
      items[i].left = lookup(tables, pair, a);
      items[i].right = lookup(tables, pair + a, b);
      tables->merge_outputs[i] = lookup(tables, pair, a + b);
      if (items[i].left < 0 || items[i].right < 0 || tables->merge_outputs[i] < 0) failed = 1;
    }
    free(pair);
  }
  if (failed) goto invalid;
  /* Reserve ranks only for existing pairs. One word marks which of the
   * 64 right-hand IDs exist in each block. */
  for (int i = 0; i < count; ++i) {
    unsigned left = items[i].left, right = items[i].right, ids = left | right;
    if (ids >= 256 && ids < COMMON_LIMIT)
      rank_block(tables, left, right)->present |= UINT64_C(1) << (right & 63);
  }
  unsigned slots = 0;
  for (unsigned i = 0; i < COMMON_LIMIT * BLOCKS_PER_ROW; ++i) {
    tables->common_blocks[i].offset = slots;
    slots += __builtin_popcountll(tables->common_blocks[i].present);
  }
  tables->common_ranks = calloc(slots ? slots : 1, sizeof(*tables->common_ranks));
  if (!tables->common_ranks) goto invalid;
  for (int i = 0; i < total; ++i) tables->first_use[i] = INT_MAX;
  for (int i = 0; i < count; ++i) {
    int left = items[i].left, right = items[i].right;
    if (i < tables->first_use[left]) tables->first_use[left] = i;
    if (i < tables->first_use[right]) tables->first_use[right] = i;
    if ((left | right) < COMMON_LIMIT) {
      int *rank;
      if ((left | right) < 256) rank = &tables->low_pair_ranks[left][right];
      else rank = &tables->common_ranks[rank_slot(rank_block(tables, left, right), UINT64_C(1) << (right & 63))];
      if (*rank) goto invalid;
      *rank = i + 1;
      continue;
    }
    unsigned at = hash_pair(left, right) & tables->pair_mask;
    uint64_t key = ((uint64_t)left << tables->symbol_bits) | (unsigned)right;
    while (tables->pair_index[at]) {
      if ((tables->pair_index[at] >> tables->rank_bits) == key) goto invalid;
      at = (at + 1) & tables->pair_mask;
    }
    tables->pair_index[at] = (key << tables->rank_bits) | (unsigned)(i + 1);
  }
  free(items);
  return 0;
invalid:
  free(items);
  return -1;
}

HarmonyTables *create_tables(const unsigned char *symbols, size_t vocab_size, int total,
                             const unsigned char *merges, size_t length, int workers) {
  HarmonyTables *tables = calloc(1, sizeof(*tables));
  if (tables && setup(tables, symbols, vocab_size, total, merges, length, workers)) {
    release_tables(tables);
    return NULL;
  }
  return tables;
}
