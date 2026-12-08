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
enum { UPPER = 1, LOWER = 2, SHARED = 4, LETTER = 8, NUMBER = 16, SPACE = 32 };
void set_page(TekkenTables *table, unsigned int page, const unsigned char *flags) {
  if (page >= 0x1100 || !flags)
    return;
  memcpy(table->pages + page * 256, flags, 256);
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
typedef struct {
  Cached cache[8192];
  unsigned char cached_bytes[8192][30];
  int cached_ids[8192][12];
} WorkerCache;
size_t worker_cache_size(void) { return sizeof(WorkerCache); }
/* For one to eight bytes, the first and last words cover every byte.
 * Cache equality also checks length, including overlapping-word cases. */
static uint64_t short_key(const unsigned char *p, int n) {
  if (n >= 4) {
    uint32_t first, last;
    memcpy(&first, p, 4);
    memcpy(&last, p + n - 4, 4);
    return ((uint64_t)first << 32) | last;
  }
  return (unsigned)p[0] | ((unsigned)p[n / 2] << 8) | ((unsigned)p[n - 1] << 16);
}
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
  unsigned h = hash_bytes(text, n);
  unsigned slot = h & 8191;
  Cached *entry = &worker->cache[slot];
  uint64_t key = n <= 8 ? short_key(text, n) : 0;
  if (entry->length == n && n <= 30 &&
      (n <= 8 ? entry->key == key : !memcmp(worker->cached_bytes[slot], text, n))) {
    if (entry->count == 1) output[0] = entry->id;
    else memcpy(output, worker->cached_ids[slot], entry->count * sizeof(int));
    return entry->count;
  }
  int word = tekken_lookup(table, text, n, h), count;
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
static int encode_span(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int size, int *out,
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
static int encode(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int size, int *out,
                  Character *chars) {
  int start = 0, used = 0;
  for (int i = 0; i < size; i++) {
    if (text[i] != '<' && text[i] != '[')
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
