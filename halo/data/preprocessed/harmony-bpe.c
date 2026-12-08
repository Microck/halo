#include <limits.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int end;
  unsigned char flags, ascii, fold;
} Character;
enum { UPPER = 1, LOWER = 2, SHARED = 4, LETTER = 8, NUMBER = 16, SPACE = 32 };
static unsigned char pages[0x110000], folds[0x110000];
static _Atomic bool ready[0x1100];
void set_page(unsigned int page, const unsigned char *flags, const unsigned char *fold) {
  memcpy(pages + page * 256, flags, 256);
  memcpy(folds + page * 256, fold, 256);
  ready[page] = true;
}
static int word_end(const Character *c, int i, bool require_lower) {
  int at = i, last_shared = -1;
  while (c[at].flags & (UPPER | SHARED)) {
    if (c[at].flags & SHARED)
      last_shared = at;
    ++at;
  }
  if (require_lower && !(c[at].flags & (LOWER | SHARED))) {
    if (last_shared < 0)
      return i;
    at = last_shared;
  }
  if (!require_lower && at == i)
    return i;
  while (c[at].flags & (LOWER | SHARED))
    ++at;
  return at;
}
static bool newline(Character c) { return c.ascii == '\r' || c.ascii == '\n'; }
static int contraction_end(const Character *c, int i, int count) {
  if (i + 1 >= count || c[i].ascii != 39)
    return i;
  unsigned a = c[i + 1].fold;
  unsigned b = i + 2 < count ? c[i + 2].fold : 0;
  if (a == 's') return i + 2;
  if ((a == 'r' && b == 'e') || (a == 'l' && b == 'l')) return i + 3;
  return i;
}
static int split_end(const Character *c, int i, int count) {
  bool prefix = !newline(c[i]) && !(c[i].flags & (LETTER | NUMBER));
  if (c[i].flags & NUMBER) {
    int end = i + 1;
    while (end < count && end - i < 3 && (c[end].flags & NUMBER)) ++end;
    return end;
  }
  int word = i + prefix;
  if (c[word].flags & LOWER) {
    do {
      word++;
    } while (c[word].flags & (LOWER | SHARED));
    return contraction_end(c, word, count);
  }
  for (int lower = 1; lower >= 0; --lower) {
    if (prefix) {
      int end = word_end(c, i + 1, lower);
      if (end > i + 1)
        return contraction_end(c, end, count);
    }
    int end = word_end(c, i, lower);
    if (end > i)
      return contraction_end(c, end, count);
  }
  int at = i + (c[i].ascii == ' ');
  if (at < count && !(c[at].flags & (SPACE | LETTER | NUMBER))) {
    while (at < count && !(c[at].flags & (SPACE | LETTER | NUMBER)))
      ++at;
    while (at < count && (newline(c[at]) || c[at].ascii == '/'))
      ++at;
    return at;
  }
  int last_newline = -1;
  at = i;
  while (c[at].flags & SPACE) {
    if (newline(c[at]))
      last_newline = at;
    ++at;
  }
  if (last_newline >= 0)
    return last_newline + 1;
  return at < count && at - i > 1 ? at - 1 : at;
}
/* The setup call owns these immutable arrays for the lifetime of one encode. */
static const unsigned char *vocab_bytes;
static const int32_t *vocab_offsets;
static int32_t *merge_outputs;
static uint64_t *pair_index;
static unsigned symbol_bits, rank_bits;
static uint64_t rank_mask;
typedef struct { unsigned hash; int32_t entry; } WordSlot;
static WordSlot *words;
static int32_t *first_use;
static unsigned word_mask, pair_mask;
static int byte_ids[256], low_pair_ranks[256][256];

static unsigned hash_bytes(const unsigned char *p, int length) {
  unsigned hash = 2166136261u;
  for (int i = 0; i < length; i++)
    hash = (hash ^ p[i]) * 16777619u;
  return hash ^ (hash >> 16);
}
static unsigned hash_pair(unsigned a, unsigned b) {
  unsigned h = a * 0x9e3779b1u + b * 0x85ebca77u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  return h ^ (h >> 15);
}
static unsigned table_mask(int count) {
  unsigned slots = 2;
  while (slots < (unsigned)count * 2u)
    slots *= 2;
  return slots - 1;
}
static int lookup(const unsigned char *s, int n, unsigned hash);
static int16_t byte_alphabet[512];
static int decode_symbols(const unsigned char *symbols, int length,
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
void release_tables(void) {
  free(words);
  free(pair_index);
  free(first_use);
  free(merge_outputs);
  free((void *)vocab_bytes);
  free((void *)vocab_offsets);
}
int setup(const unsigned char *symbols, const int32_t *offsets, int total,
          int first, const unsigned char *parts, const int32_t *part_offsets,
          int num_merges) {
  if (total < first + 256 || total > 0x1000000 || num_merges < 0 ||
      num_merges > 0x1000000)
    return -1;
  symbol_bits = 32u - __builtin_clz((unsigned)total - 1);
  rank_bits = num_merges ? 32u - __builtin_clz((unsigned)num_merges) : 1;
  if (2 * symbol_bits + rank_bits > 64) return -1;
  rank_mask = (UINT64_C(1) << rank_bits) - 1;
  unsigned char *raw = malloc(offsets[total]);
  int32_t *ends = malloc((size_t)(total + 1) * sizeof(*ends));
  merge_outputs = malloc((size_t)num_merges * sizeof(*merge_outputs));
  vocab_bytes = raw;
  vocab_offsets = ends;
  memset(byte_ids, -1, sizeof(byte_ids));
  word_mask = table_mask(total);
  pair_mask = table_mask(num_merges);
  words = calloc(word_mask + 1, sizeof(*words));
  pair_index = calloc(pair_mask + 1, sizeof(*pair_index));
  first_use = malloc((size_t)total * sizeof(*first_use));
  if (!words || !pair_index || !first_use || !raw || !ends || !merge_outputs)
    return -1;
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
    length = decode_symbols(text, length, raw + held);
    if (length < 1) return -1;
    if (length == 1) byte_ids[raw[held]] = id;
    unsigned hash = hash_bytes(raw + held, length);
    unsigned at = hash & word_mask;
    while (words[at].entry)
      at = (at + 1) & word_mask;
    words[at] = (WordSlot){hash, id + 1};
    held += length;
    ends[id + 1] = held;
  }
  for (int i = 0; i < 256; ++i) if (byte_ids[i] < 0) return -1;
  int max_size = 0;
  for (int i = 0; i < num_merges; i++) {
    int size = part_offsets[2 * i + 2] - part_offsets[2 * i];
    if (size > max_size)
      max_size = size;
  }
  unsigned char *pair = malloc(max_size ? max_size : 1);
  if (!pair)
    return -1;
  for (int i = 0; i < total; ++i) first_use[i] = INT_MAX;
  for (int i = 0; i < num_merges; i++) {
    int p = 2 * i;
    int a = decode_symbols(parts + part_offsets[p],
                           part_offsets[p + 1] - part_offsets[p], pair);
    if (a < 0) {
      free(pair);
      return -1;
    }
    int b = decode_symbols(parts + part_offsets[p + 1],
                           part_offsets[p + 2] - part_offsets[p + 1], pair + a);
    if (b < 0) {
      free(pair);
      return -1;
    }
    int left = lookup(pair, a, hash_bytes(pair, a));
    int right = lookup(pair + a, b, hash_bytes(pair + a, b));
    int merged = lookup(pair, a + b, hash_bytes(pair, a + b));
    if (left < first || right < first || merged < first) {
      free(pair);
      return -1;
    }
    if (i < first_use[left]) first_use[left] = i;
    if (i < first_use[right]) first_use[right] = i;
    if ((left | right) < 256)
      low_pair_ranks[left][right] = i + 1;
    merge_outputs[i] = merged;
    unsigned at = hash_pair(left, right) & pair_mask;
    while (pair_index[at])
      at = (at + 1) & pair_mask;
    uint64_t key = ((uint64_t)left << symbol_bits) | (unsigned)right;
    pair_index[at] = (key << rank_bits) | (unsigned)(i + 1);
  }
  free(pair);
  return 0;
}
static int lookup(const unsigned char *s, int n, unsigned hash) {
  unsigned at = hash & word_mask;
  while (words[at].entry) {
    int id = words[at].entry - 1;
    if (words[at].hash == hash && vocab_offsets[id + 1] - vocab_offsets[id] == n &&
        !memcmp(s, vocab_bytes + vocab_offsets[id], n))
      return id;
    at = (at + 1) & word_mask;
  }
  return -1;
}
static int rank_of(int a, int b) {
  if ((a | b) < 256) {
    int rank = low_pair_ranks[a][b];
    return rank ? rank - 1 : INT_MAX;
  }
  /* The complete pair and its rank fit in one word for this vocabulary.
   * Probing never needs a second random read to identify a collision. */
  uint64_t key = ((uint64_t)a << symbol_bits) | (unsigned)b;
  unsigned at = hash_pair(a, b) & pair_mask;
  while (pair_index[at]) {
    uint64_t entry = pair_index[at];
    if ((entry >> rank_bits) == key)
      return (int)(entry & rank_mask) - 1;
    at = (at + 1) & pair_mask;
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
    ids[at] = merge_outputs[best];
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
  unsigned char length, count, bytes[30];
  int ids[12];
} Cached;
static _Thread_local Cached cache[8192];
static int emit(const unsigned char *text, int n, int *output) {
  unsigned h = hash_bytes(text, n);
  Cached *entry = &cache[h & 8191];
  if (entry->length == n && n <= 30 && !memcmp(entry->bytes, text, n)) {
    memcpy(output, entry->ids, entry->count * sizeof(int));
    return entry->count;
  }
  int word = lookup(text, n, h), count;
  if (word >= 0) {
    output[0] = word;
    count = 1;
  } else {
    count = n;
    for (int i = 0; i < n; i++)
      output[i] = byte_ids[text[i]];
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
      int merged = merge_outputs[best];
      if (first_use[merged] > best) {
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
  }
  if (n <= 30 && count <= 12) {
    entry->length = n;
    entry->count = count;
    memcpy(entry->bytes, text, n);
    memcpy(entry->ids, output, count * sizeof(int));
  }
  return count;
}
static int encode_span(const unsigned char *text, int size, int *out,
                       Character *chars) {
  int count = 0;
  for (int i = 0; i < size;) {
    unsigned char first = text[i++];
    unsigned cp = first;
    if (first >= 128) {
      if (first < 0xc2 || first > 0xf4)
        return -1;
      int more = first < 224 ? 1 : first < 240 ? 2 : 3;
      if (size - i < more)
        return -1;
      unsigned min = more == 1 ? 0x80 : more == 2 ? 0x800 : 0x10000;
      cp = first & (0x7f >> (more + 1));
      while (more--) {
        unsigned b = text[i++];
        if ((b & 0xc0) != 0x80)
          return -1;
        cp = (cp << 6) | (b & 63);
      }
      if (cp < min || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
        return -1;
    }
    if (!ready[cp >> 8])
      return -2 - (int)(cp >> 8);
    chars[count++] = (Character){i, pages[cp], cp < 128 ? cp : 0, folds[cp]};
  }
  chars[count] = (Character){size, 0, 0};
  int used = 0, pos = 0;
  for (int i = 0; i < count;) {
    int end = split_end(chars, i, count);
    if (end <= i)
      return -1;
    int next = chars[end - 1].end,
        tokens = emit(text + pos, next - pos, out + used);
    if (tokens < 0)
      return tokens;
    used += tokens;
    pos = next;
    i = end;
  }
  return used;
}
typedef struct {
  const unsigned char *text;
  int size, id;
} Marker;
static const Marker *markers;
static int num_markers;
void set_markers(const Marker *items, int count) {
  markers = items;
  num_markers = count;
}

static int encode(const unsigned char *text, int size, int *out, Character *chars) {
  int start = 0, at = 0, used = 0;
  while (at < size) {
    const unsigned char *p = memchr(text + at, '<', size - at);
    if (!p) break;
    at = (int)(p - text) + 1;
    if (at == size || text[at] != '|') continue;
    int pos = at - 1;
    for (int i = 0; i < num_markers; ++i) {
      Marker m = markers[i];
      if (m.size > size - pos || memcmp(p, m.text, m.size)) continue;
      int count = encode_span(text + start, pos - start, out + used, chars);
      if (count < 0) return count;
      used += count;
      out[used++] = m.id;
      start = at = pos + m.size;
      break;
    }
  }
  int count = encode_span(text + start, size - start, out + used, chars);
  return count < 0 ? count : used + count;
}
int encode_rows(const unsigned char *text, const int32_t *starts, int rows,
                int *cursor, int *boundaries, int *output, int eos) {
  int longest = 0;
  for (int i = *cursor; i < rows; i++) {
    int n = starts[i + 1] - starts[i];
    if (n > longest)
      longest = n;
  }
  Character *scratch = malloc(((size_t)longest + 1) * sizeof(*scratch));
  if (!scratch)
    return -1;
  int status = 0;
  for (; *cursor < rows; ++*cursor) {
    int i = *cursor, n = starts[i + 1] - starts[i], used = boundaries[i];
    int count = n ? encode(text + starts[i], n, output + used, scratch) : 0;
    if (count < 0) {
      status = count;
      break;
    }
    used += count;
    if (!n)
      output[used++] = 0;
    else if (eos >= 0)
      output[used++] = eos;
    boundaries[i + 1] = used;
  }
  free(scratch);
  return status;
}
