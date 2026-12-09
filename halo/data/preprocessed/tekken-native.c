#include "tekken-bpe.h"
#include <limits.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int end;
  unsigned char flags, ascii;
} Character;
enum { UPPER = 1, LOWER = 2, SHARED = 4, LETTER = 8, NUMBER = 16, SPACE = 32, HIGH = 64 };
void set_page(TekkenTables *table, unsigned int page, const unsigned char *flags) {
  if (page >= 0x1100 || !flags)
    return;
  memcpy(table->pages + page * 256, flags, 256);
  if (!page)
    for (int b = 0; b < 256; b++)
      table->classes[b] = b < 128 ? flags[b] : HIGH;
  table->ready[page] = true;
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
static int split_end(const Character *c, int i, int count) {
  bool prefix = !newline(c[i]) && !(c[i].flags & (LETTER | NUMBER));
  if (c[i].flags & NUMBER)
    return i + 1;
  int word = i + prefix;
  if (c[word].flags & LOWER) {
    do {
      word++;
    } while (c[word].flags & (LOWER | SHARED));
    return word;
  }
  for (int lower = 1; lower >= 0; --lower) {
    if (prefix) {
      int end = word_end(c, i + 1, lower);
      if (end > i + 1)
        return end;
    }
    int end = word_end(c, i, lower);
    if (end > i)
      return end;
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
/* Each thread has a bounded cache; hash collisions evict entries, never stand
 * in for byte equality. */
/* Common short pieces keep their complete byte key and single output ID
 * in one compact entry. Longer bytes and multiple IDs are read only as needed. */
typedef struct {
  uint64_t key;
  int id;
  unsigned char length, count;
} Cached;
/* 8192 slots keep a worker's cache near its private L2; a larger cache hits
 * more often but costs more in misses than it saves in merges. */
enum { CACHE_SLOTS = 8192 };
typedef struct {
  Cached cache[CACHE_SLOTS];
  unsigned char cached_bytes[CACHE_SLOTS][30];
  int cached_ids[CACHE_SLOTS][12];
} WorkerCache;
size_t worker_cache_size(void) { return sizeof(WorkerCache); }
/* Long pieces use the same rank order and leftmost tie break as the short
 * loop. Each merge only changes its two neighboring candidate pairs. */
typedef struct {
  int rank, pos;
} Candidate;
static bool earlier(Candidate a, Candidate b) {
  return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos);
}
static void enqueue(const TekkenTables *table, Candidate *heap, size_t *size, int left, int right,
                    const int *ids) {
  if (left < 0 || right < 0)
    return;
  Candidate value = {tekken_rank_of(table, ids[left], ids[right]), left};
  if (value.rank == INT_MAX)
    return;
  size_t child = (*size)++;
  while (child && earlier(value, heap[(child - 1) / 2])) {
    heap[child] = heap[(child - 1) / 2];
    child = (child - 1) / 2;
  }
  heap[child] = value;
}
static Candidate pop(Candidate *heap, size_t *size) {
  Candidate first = heap[0], last = heap[--*size];
  size_t at = 0;
  while (2 * at + 1 < *size) {
    size_t child = 2 * at + 1;
    if (child + 1 < *size && earlier(heap[child + 1], heap[child]))
      ++child;
    if (!earlier(heap[child], last))
      break;
    heap[at] = heap[child];
    at = child;
  }
  heap[at] = last;
  return first;
}
static int merge_long(const TekkenTables *table, const unsigned char *text, int n, int *ids) {
  if ((size_t)n > SIZE_MAX / (3 * sizeof(Candidate)))
    return -1;
  int *links = malloc((size_t)n * 2 * sizeof(*links));
  /* At most n-1 initial candidates and two new candidates per merge. */
  Candidate *heap = malloc((size_t)n * 3 * sizeof(*heap));
  if (!links || !heap) {
    free(links);
    free(heap);
    return -1;
  }
  int *next = links, *prev = links + n;
  size_t size = 0;
  for (int i = 0; i < n; ++i) {
    ids[i] = table->special_count + text[i];
    prev[i] = i - 1;
    next[i] = i + 1 < n ? i + 1 : -1;
    enqueue(table, heap, &size, i - 1, i, ids);
  }
  while (size) {
    Candidate best = pop(heap, &size);
    int left = best.pos, right = next[left];
    if (right < 0 || ids[left] != table->pairs[3 * best.rank] ||
        ids[right] != table->pairs[3 * best.rank + 1])
      continue;
    ids[left] = table->pairs[3 * best.rank + 2];
    ids[right] = -1;
    next[left] = next[right];
    if (next[left] >= 0)
      prev[next[left]] = left;
    enqueue(table, heap, &size, prev[left], left, ids);
    enqueue(table, heap, &size, left, next[left], ids);
  }
  int count = 0;
  for (int i = 0; i < n; ++i)
    if (ids[i] >= 0)
      ids[count++] = ids[i];
  free(links);
  free(heap);
  return count;
}
/* A merge changes only its two neighboring ranks. Keep the others rather
 * than repeating every hash lookup after removing one symbol. */
static int merge_short(const TekkenTables *table, int *ids, int count) {
  int ranks[256];
  for (int i = 1; i < count; ++i)
    ranks[i - 1] = tekken_rank_of(table, ids[i - 1], ids[i]);
  while (count > 1) {
    int best = INT_MAX, at = 0;
    for (int i = 0; i < count - 1; ++i) {
      if (ranks[i] < best) {
        best = ranks[i];
        at = i;
      }
    }
    if (best == INT_MAX)
      break;
    ids[at] = table->pairs[best * 3 + 2];
    --count;
    size_t tail = (size_t)(count - at - 1) * sizeof(int);
    memmove(ids + at + 1, ids + at + 2, tail);
    memmove(ranks + at, ranks + at + 1, tail);
    if (at)
      ranks[at - 1] = tekken_rank_of(table, ids[at - 1], ids[at]);
    if (at + 1 < count)
      ranks[at] = tekken_rank_of(table, ids[at], ids[at + 1]);
  }
  return count;
}
static int emit(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int n, int *output) {
  if (!n) return 0;
  if (n <= 16) {
    int id = tekken_find_short(table, text, n);
    if (id >= 0) {
      output[0] = id;
      return 1;
    }
  }
  unsigned h = hash_bytes(text, n);
  unsigned slot = h & (CACHE_SLOTS - 1);
  Cached *entry = &worker->cache[slot];
  uint64_t key = n <= 8 ? short_key(text, n) : 0;
  if (entry->length == n && n <= 30 &&
      (n <= 8 ? entry->key == key : !memcmp(worker->cached_bytes[slot], text, n))) {
    if (entry->count == 1) output[0] = entry->id;
    else memcpy(output, worker->cached_ids[slot], entry->count * sizeof(int));
    return entry->count;
  }
  int word = n <= 16 ? -1 : tekken_lookup(table, text, n, h), count;
  if (word >= table->special_count) {
    output[0] = word;
    count = 1;
  } else {
    if (n > 256)
      return merge_long(table, text, n, output);
    count = n;
    for (int i = 0; i < n; i++)
      output[i] = table->special_count + text[i];
    count = merge_short(table, output, count);
  }
  if (n <= 30 && count <= 12) {
    entry->length = n;
    entry->count = count;
    entry->key = key;
    entry->id = output[0];
    if (n > 8) memcpy(worker->cached_bytes[slot], text, n);
    if (count > 1) memcpy(worker->cached_ids[slot], output, count * sizeof(int));
  }
  return count;
}
static int encode_unicode(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int size, int *out,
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
    if (!table->ready[cp >> 8])
      return -2 - (int)(cp >> 8);
    chars[count++] = (Character){i, table->pages[cp], cp < 128 ? cp : 0};
  }
  chars[count] = (Character){size, 0, 0};
  int used = 0, pos = 0;
  for (int i = 0; i < count;) {
    int end = split_end(chars, i, count);
    if (end <= i)
      return -1;
    int next = chars[end - 1].end,
        tokens = emit(table, worker, text + pos, next - pos, out + used);
    if (tokens < 0)
      return tokens;
    used += tokens;
    pos = next;
    i = end;
  }
  return used;
}
/* ASCII pieces decided entirely by ASCII bytes. Character classes come from
 * page 0, which the HF regex classified. Returns the piece length, or 0 when
 * a byte >= 0x80 could extend the piece or decide its lookahead; the caller
 * then hands that stretch to encode_unicode. */
static int ascii_end(const unsigned char *k, const unsigned char *s, int n) {
  unsigned a = k[s[0]];
  if (a & (HIGH | NUMBER))
    return (a & NUMBER) != 0;
  int i = 0;
  if (!(a & LETTER) && s[0] != '\r' && s[0] != '\n' && n > 1) {
    /* Optional prefix before a letter run. */
    unsigned b = k[s[1]];
    if (b & HIGH)
      return 0;
    i = (b & LETTER) != 0;
  }
  if (i || (a & LETTER)) {
    while (i < n && (k[s[i]] & UPPER))
      ++i;
    /* Eight bytes at a time through ASCII lowercase runs: a byte is a-z when
     * adding 0x1f sets its top bit and adding 0x05 does not, and ~w excludes
     * bytes from 0x80. Only bytes from 0xe1 carry into the next byte, and they
     * are not a-z themselves, so the first byte that is not a-z is exact. */
    while (i + 8 <= n) {
      uint64_t w = load64(s + i);
      uint64_t lower = (w + 0x1f1f1f1f1f1f1f1full) & ~(w + 0x0505050505050505ull) & ~w & 0x8080808080808080ull;
      if (lower != 0x8080808080808080ull) {
        i += __builtin_ctzll(~lower & 0x8080808080808080ull) >> 3;
        goto run_end;
      }
      i += 8;
    }
    while (i < n && (k[s[i]] & LOWER))
      ++i;
  run_end:
    return i < n && (k[s[i]] & HIGH) ? 0 : i;
  }
  int at = s[0] == ' ';
  if (at < n && !(k[s[at]] & (SPACE | LETTER | NUMBER))) {
    if (k[s[at]] & HIGH)
      return 0;
    do
      ++at;
    while (at < n && !(k[s[at]] & (SPACE | LETTER | NUMBER | HIGH)));
    if (at < n && (k[s[at]] & HIGH))
      return 0;
    while (at < n && (s[at] == '\r' || s[at] == '\n' || s[at] == '/'))
      ++at;
    return at;
  }
  int last_newline = 0;
  i = 0;
  while (i < n && (k[s[i]] & SPACE)) {
    if (s[i] == '\r' || s[i] == '\n')
      last_newline = i + 1;
    ++i;
  }
  if (i < n && (k[s[i]] & HIGH))
    return 0;
  if (last_newline)
    return last_newline;
  return i < n && i > 1 ? i - 1 : i;
}
static bool ascii_alnum(const unsigned char *k, unsigned c) { return k[c] & (LETTER | NUMBER); }
static bool ascii_alpha(const unsigned char *k, unsigned c) { return k[c] & LETTER; }
static int encode_span(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int size, int *out,
                       Character *chars) {
  if (!table->ready[0])
    return -2;
  const unsigned char *f = table->classes;
  int used = 0, pos = 0;
  while (pos < size) {
    int n = ascii_end(f, text + pos, size - pos), count;
    if (n) {
      count = emit(table, worker, text + pos, n, out + used);
    } else {
      /* A space after an ASCII letter or digit and before an ASCII letter
       * always starts a new piece: no alternative crosses it. */
      int end = pos + 1;
      while (end < size) {
        const unsigned char *space = memchr(text + end, ' ', size - end);
        if (!space) {
          end = size;
          break;
        }
        end = space - text;
        if (end + 1 < size && ascii_alpha(f, text[end + 1]) && ascii_alnum(f, text[end - 1]))
          break;
        ++end;
      }
      n = end - pos;
      count = encode_unicode(table, worker, text + pos, n, out + used, chars);
    }
    if (count < 0)
      return count;
    used += count;
    pos += n;
  }
  return used;
}
static int encode(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int size, int *out,
                  Character *chars) {
  int start = 0, used = 0;
  for (int i = 0; i < size; i++) {
    if ((text[i] != '<' && text[i] != '[') || i + 1 == size || !table->opens[text[i] == '['][text[i + 1]])
      continue;
    int end = -1, id = -1;
    for (int j = i + 1; j < size && j - i < table->longest_special; j++) {
      if (text[j] != '>' && text[j] != ']')
        continue;
      int n = j - i + 1, word = tekken_lookup(table, text + i, n, hash_bytes(text + i, n));
      if (word >= 0 && word < table->special_count) {
        end = j + 1;
        id = word;
      }
    }
    if (end < 0)
      continue;
    int n = encode_span(table, worker, text + start, i - start, out + used, chars);
    if (n < 0)
      return n;
    used += n;
    out[used++] = id;
    start = end;
    i = end - 1;
  }
  int count = encode_span(table, worker, text + start, size - start, out + used, chars);
  return count < 0 ? count : used + count;
}
int encode_rows(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, const int32_t *starts, int rows,
                int *cursor, int *boundaries, int *output, int eos) {
  if (!cursor || rows < 0 || *cursor < 0 || *cursor > rows ||
      !starts || !boundaries || (rows && !output) || starts[*cursor] < 0 ||
      boundaries[*cursor] < 0)
    return -1;
  int longest = 0;
  for (int i = *cursor; i < rows; i++) {
    if (starts[i + 1] < starts[i] || (!text && starts[i + 1] != starts[i]))
      return -1;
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
    if (used > INT_MAX - n - 1) {
      status = -1;
      break;
    }
    int count = n ? encode(table, worker, text + starts[i], n, output + used, scratch) : 0;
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
#include "tekken-unicode.c"
