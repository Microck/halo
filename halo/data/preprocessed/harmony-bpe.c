#include "harmony-tables.h"



typedef struct {
  int end;
  unsigned char flags, ascii, fold;
} Character;
enum { UPPER = 1, LOWER = 2, SHARED = 4, LETTER = 8, NUMBER = 16, SPACE = 32 };

void set_page(HarmonyTables *tables, unsigned int page, const unsigned char *flags, const unsigned char *fold) {
  memcpy(tables->pages + page * 256, flags, 256);
  memcpy(tables->folds + page * 256, fold, 256);
  tables->ready[page] = true;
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
static int rank_of(const HarmonyTables *tables, int a, int b) {
  if ((a | b) < 256) {
    int rank = tables->low_pair_ranks[a][b];
    return rank ? rank - 1 : INT_MAX;
  }
  if ((a | b) < COMMON_LIMIT) {
    RankBlock *block = rank_block(tables, a, b);
    uint64_t bit = UINT64_C(1) << (b & 63);
    return block->present & bit ? tables->common_ranks[rank_slot(block, bit)] - 1 : INT_MAX;
  }
  /* The complete pair and its rank fit in one word for this vocabulary.
   * Probing never needs a second random read to identify a collision. */
  uint64_t key = ((uint64_t)a << tables->symbol_bits) | (unsigned)b;
  unsigned at = hash_pair(a, b) & tables->pair_mask;
  while (tables->pair_index[at]) {
    uint64_t entry = tables->pair_index[at];
    if ((entry >> tables->rank_bits) == key)
      return (int)(entry & tables->rank_mask) - 1;
    at = (at + 1) & tables->pair_mask;
  }
  return INT_MAX;
}
/* Merging one pair changes at most two neighboring ranks. Most BPE
 * pieces fit in a small stack buffer, including words absent from the vocab. */
static int merge_short(const HarmonyTables *tables, int *ids, int count) {
  int ranks[256];
  for (int i = 1; i < count; ++i) ranks[i-1] = rank_of(tables, ids[i-1], ids[i]);
  while (count > 1) {
    int best = INT_MAX, at = 0;
    for (int i = 0; i < count-1; ++i) {
      if (ranks[i] < best) { best = ranks[i]; at = i; }
    }
    if (best == INT_MAX) break;
    ids[at] = tables->merge_outputs[best];
    --count;
    size_t tail = (size_t)(count-at-1) * sizeof(int);
    memmove(ids+at+1, ids+at+2, tail);
    memmove(ranks+at, ranks+at+1, tail);
    if (at) ranks[at-1] = rank_of(tables, ids[at-1], ids[at]);
    if (at+1 < count) ranks[at] = rank_of(tables, ids[at], ids[at+1]);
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
typedef struct {
  Cached cache[16384];
  CachedTail tails[16384];
} WorkerCache;
size_t worker_cache_size(void) { return sizeof(WorkerCache); }
static int emit(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, int n, int *output) {
  if (n == 1) {
    output[0] = tables->byte_ids[text[0]];
    return 1;
  }
  if (n == 2) {
    int word = tables->two_byte_ids[((unsigned)text[0] << 8) | text[1]];
    if (word) {
      output[0] = word - 1;
      return 1;
    }
    output[0] = tables->byte_ids[text[0]];
    output[1] = tables->byte_ids[text[1]];
    return 2;
  }

  uint64_t key = word_key(text, n);
  unsigned h = word_hash(key, n);
  unsigned slot = h & 16383;
  Cached *entry = &worker->cache[slot];
  CachedTail *tail = &worker->tails[slot];
  if (entry->length == n && entry->key == key && (n <= 8 || (n <= 22 && !memcmp(tail->bytes, text, n)))) {
    if (entry->count == 1) output[0] = entry->id;
    else memcpy(output, tail->ids, entry->count * sizeof(int));
    return entry->count;
  }
  int word = lookup_key(tables, text, n, key, h), count;
  if (word >= 0) {
    output[0] = word;
    count = 1;
  } else {
    count = n;
    for (int i = 0; i < n; i++)
      output[i] = tables->byte_ids[text[i]];
    if (n <= 256) count = merge_short(tables, output, count);
    while (n > 256 && count > 1) {
      int best = INT_MAX, index = -1;
      for (int i = 1; i < count; i++) {
        int rank = rank_of(tables, output[i - 1], output[i]);
        if (rank < best) {
          best = rank;
          index = i;
        }
      }
      if (index < 0)
        break;
      int merged = tables->merge_outputs[best];
      if (tables->first_use[merged] > best) {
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
static int encode_unicode(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, int size, int *out,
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
    if (!tables->ready[cp >> 8])
      return -2 - (int)(cp >> 8);
    chars[count++] = (Character){i, tables->pages[cp], cp < 128 ? cp : 0, tables->folds[cp]};
  }
  chars[count] = (Character){size, 0, 0};
  int used = 0, pos = 0;
  for (int i = 0; i < count;) {
    int end = split_end(chars, i, count);
    if (end <= i)
      return -1;
    int next = chars[end - 1].end,
        tokens = emit(tables, worker, text + pos, next - pos, out + used);
    if (tokens < 0)
      return tokens;
    used += tokens;
    pos = next;
    i = end;
  }
  return used;
}
static bool ascii_letter(unsigned c) { return ((c | 32u) - 'a') < 26; }
static bool ascii_digit(unsigned c) { return c - '0' < 10; }
static bool ascii_space(unsigned c) { return c == ' ' || c - 9 < 5; }

/* At a known regex boundary, consume one complete ASCII piece. Defer a
 * possible Unicode continuation to the same splitter used by the base. */
static int ascii_end(const unsigned char *s, int n) {
  unsigned c = s[0];
  if (c >= 128) return 0;
  if (ascii_digit(c)) {
    int i = 1;
    while (i < n && i < 3 && ascii_digit(s[i])) ++i;
    return i == 3 || i == n || s[i] < 128 ? i : 0;
  }

  int word = !ascii_letter(c) && c != '\r' && c != '\n';
  int i = word;
  while (i < n && (unsigned)(s[i] - 'A') < 26) ++i;
  while (i < n && (unsigned)(s[i] - 'a') < 26) ++i;
  if (i > word) {
    if (i < n && s[i] >= 128) return 0;
    if (i + 1 < n && s[i] == 39) {
      unsigned a = s[i+1] | 32u;
      if (s[i+1] >= 128) return 0;
      if (a == 's' || a == 't' || a == 'm' || a == 'd') return i+2;
      if (i + 2 < n && (a == 'r' || a == 'v' || a == 'l')) {
        if (s[i+2] >= 128) return 0;
        unsigned b = s[i+2] | 32u;
        if ((a == 'l' && b == 'l') || (a != 'l' && b == 'e')) return i+3;
      }
    }
    return i;
  }
  i = c == ' ';
  if (i < n && s[i] >= 128) return 0;
  if (i < n && !ascii_space(s[i]) && !ascii_letter(s[i]) && !ascii_digit(s[i])) {
    do { ++i; } while (i < n && s[i] < 128 && !ascii_space(s[i]) && !ascii_letter(s[i]) && !ascii_digit(s[i]));
    if (i < n && s[i] >= 128) return 0;
    while (i < n && (s[i] == '\r' || s[i] == '\n' || s[i] == '/')) ++i;
    return i;
  }
  i = 0;
  int last_newline = 0;
  while (i < n && ascii_space(s[i])) {
    if (s[i] == '\r' || s[i] == '\n') last_newline = i + 1;
    ++i;
  }
  if (i < n && s[i] >= 128) return 0;
  return last_newline ? last_newline : i - (i < n && i > 1);
}

static int encode_span(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, int size, int *out, Character *chars) {
  int used = 0, pos = 0;
  while (pos < size) {
    int n = ascii_end(text + pos, size - pos);
    int count;
    if (n) {
      count = emit(tables, worker, text + pos, n, out + used);
    } else {
      /* A space between an ASCII alphanumeric and an ASCII letter starts
       * a new regex piece, including after a run of non-ASCII input. */
      int end = pos + 1;
      while (end < size) {
        const unsigned char *space = memchr(text + end, ' ', size - end);
        if (!space) { end = size; break; }
        end = space - text;
        if (end + 1 < size && ascii_letter(text[end+1]) &&
            (ascii_letter(text[end-1]) || ascii_digit(text[end-1]))) break;
        ++end;
      }
      n = end - pos;
      count = encode_unicode(tables, worker, text + pos, n, out + used, chars);
    }
    if (count < 0) return count;
    used += count;
    pos += n;
  }
  return used;
}

void set_markers(HarmonyTables *tables, const Marker *items, int count) {
  tables->markers = items;
  tables->num_markers = count;
}

static int encode(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, int size, int *out, Character *chars) {
  int start = 0, at = 0, used = 0;
  while (at < size) {
    const unsigned char *p = memchr(text + at, '<', size - at);
    if (!p) break;
    at = (int)(p - text) + 1;
    if (at == size || text[at] != '|') continue;
    int pos = at - 1;
    for (int i = 0; i < tables->num_markers; ++i) {
      Marker m = tables->markers[i];
      if (m.size > size - pos || memcmp(p, m.text, m.size)) continue;
      int count = encode_span(tables, worker, text + start, pos - start, out + used, chars);
      if (count < 0) return count;
      used += count;
      out[used++] = m.id;
      start = at = pos + m.size;
      break;
    }
  }
  int count = encode_span(tables, worker, text + start, size - start, out + used, chars);
  return count < 0 ? count : used + count;
}
int encode_rows(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, const int32_t *starts, int rows,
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
    int count = n ? encode(tables, worker, text + starts[i], n, output + used, scratch) : 0;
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
