/* Read the two large tables directly into packed string buffers. Metadata
 * stays with the JSON parser. Unsupported spellings or table layouts use HF. */
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
void release_tables(TekkenTables *table) {
  free(table->words);
  free(table->pair_index);
  free((void *)table->pairs);
  free((void *)table->vocab_bytes);
  free((void *)table->vocab_offsets);
  free(table);
}
static int setup(TekkenTables *table, const unsigned char *symbols, const int32_t *offsets, int total,
          int first, const unsigned char *parts, const int32_t *part_offsets,
          int num_merges) {
  if (!symbols || !offsets || first < 0 || total < 256 ||
      first > total - 256 || total > 0x1000000 || num_merges < 0 ||
      num_merges > 0x1000000)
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
  table->pair_index = calloc(table->pair_mask + 1, sizeof(*table->pair_index));
  if (!table->words || !table->pair_index || !raw || !ends || !merge_data)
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
  int max_size = 0;
  for (int i = 0; i < num_merges; i++) {
    int size = part_offsets[2 * i + 2] - part_offsets[2 * i];
    if (size > max_size)
      max_size = size;
  }
  unsigned char *pair = malloc(max_size ? max_size : 1);
  if (!pair)
    return -1;
  for (int i = 0; i < num_merges; i++) {
    int p = 2 * i;
    int a = decode_symbols(byte_alphabet, parts + part_offsets[p],
                           part_offsets[p + 1] - part_offsets[p], pair);
    if (a < 0) {
      free(pair);
      return -1;
    }
    int b = decode_symbols(byte_alphabet, parts + part_offsets[p + 1],
                           part_offsets[p + 2] - part_offsets[p + 1], pair + a);
    if (b < 0) {
      free(pair);
      return -1;
    }
    int left = tekken_lookup(table, pair, a, hash_bytes(pair, a));
    int right = tekken_lookup(table, pair + a, b, hash_bytes(pair + a, b));
    int merged = tekken_lookup(table, pair, a + b, hash_bytes(pair, a + b));
    if (left < first || right < first || merged < first) {
      free(pair);
      return -1;
    }
    merge_data[3 * i] = left;
    merge_data[3 * i + 1] = right;
    merge_data[3 * i + 2] = merged;
    unsigned at = hash_pair(left, right) & table->pair_mask;
    while (table->pair_index[at]) {
      int old = 3 * (table->pair_index[at] - 1);
      if (merge_data[old] == left && merge_data[old + 1] == right) {
        free(pair);
        return -1;
      }
      at = (at + 1) & table->pair_mask;
    }
    table->pair_index[at] = i + 1;
  }
  free(pair);
  return 0;
}

TekkenTables *build_tables(const unsigned char *symbols, const int32_t *offsets, int total,
                           int first, const unsigned char *parts, const int32_t *part_offsets,
                           int num_merges) {
  TekkenTables *table = calloc(1, sizeof(*table));
  if (table && setup(table, symbols, offsets, total, first, parts, part_offsets, num_merges)) {
    release_tables(table);
    return NULL;
  }
  return table;
}
