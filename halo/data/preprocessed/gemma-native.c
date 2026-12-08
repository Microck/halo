#include "gemma-tables.h"
#include <stdlib.h>

typedef struct {
  uint8_t length, count, bytes[30];
  int ids[12];
} Cached;
static _Thread_local Cached cache[16384];

/* On long unbroken spans, keep active symbols in a linked list and take
 * candidates in (rank, original position) order. Adjacent merges can
 * leave stale heap entries; the live pair must still have the recorded rank. */
typedef struct {
  int prev, next;
} Link;
typedef struct {
  uint64_t *entries;
  size_t size;
} Heap;
static void offer(Heap *heap, int rank, int index) {
  if (rank == INT_MAX)
    return;
  uint64_t key = ((uint64_t)rank << 32) | (unsigned)index;
  size_t child = heap->size++;
  while (child) {
    size_t parent = (child - 1) / 2;
    if (heap->entries[parent] <= key)
      break;
    heap->entries[child] = heap->entries[parent];
    child = parent;
  }
  heap->entries[child] = key;
}
static uint64_t take(Heap *heap) {
  uint64_t first = heap->entries[0], last = heap->entries[--heap->size];
  size_t at = 0;
  while (2 * at + 1 < heap->size) {
    size_t i = 2 * at + 1;
    if (i + 1 < heap->size && heap->entries[i + 1] < heap->entries[i])
      i++;
    if (last <= heap->entries[i])
      break;
    heap->entries[at] = heap->entries[i];
    at = i;
  }
  heap->entries[at] = last;
  return first;
}
static int merge_long(const GemmaModel *model, int *ids, int n) {
  Link *links = malloc((size_t)n * sizeof(Link));
  /* Up to n initial pairs, plus two insertions per successful merge. */
  Heap heap = {malloc(3 * (size_t)n * sizeof(uint64_t)), 0};
  if (!links || !heap.entries) {
    free(links);
    free(heap.entries);
    return -1;
  }
  for (int i = 0; i < n; i++) {
    links[i] = (Link){i - 1, i + 1};
    if (i + 1 < n)
      offer(&heap, rank_of(model, ids[i], ids[i + 1]), i);
  }
  while (heap.size) {
    uint64_t key = take(&heap);
    int i = (int)(uint32_t)key, right = links[i].next, r = (int)(key >> 32);
    if (right < 0 || right >= n || ids[i] != model->merges[r].left ||
        ids[right] != model->merges[r].right)
      continue;
    int before = links[i].prev, after = links[right].next;
    ids[i] = model->merges[r].token;
    links[i].next = after;
    links[right].next = -1;
    if (after < n) {
      links[after].prev = i;
      offer(&heap, rank_of(model, ids[i], ids[after]), i);
    }
    if (before >= 0)
      offer(&heap, rank_of(model, ids[before], ids[i]), before);
  }
  int write = 0;
  for (int i = 0; i < n; i = links[i].next)
    ids[write++] = ids[i];
  free(links);
  free(heap.entries);
  return write;
}

/* A sampled hash selects a cache slot only. Matching bytes prove every
 * hit. */
static unsigned cache_slot(const unsigned char *s, int n) {
  uint32_t first = 0, last = 0;
  if (n >= 4) {
    memcpy(&first, s, 4);
    memcpy(&last, s + n - 4, 4);
  } else {
    for (int i = 0; i < n; i++)
      first = (first << 8) | s[i];
  }
  return hash_pair(first ^ (unsigned)n, last) & 16383;
}
/* Merge the lowest-ranked pair, breaking equal ranks by leftmost
 * position. A hit in the vocabulary alone does not establish its BPE encoding.
 */
static int emit(const GemmaModel *model, const unsigned char *s, int n,
                int *out) {
  if (!n)
    return 0;
  Cached *entry = &cache[cache_slot(s, n)];
  if (n <= 30 && entry->length == n && !memcmp(entry->bytes, s, n)) {
    memcpy(out, entry->ids, entry->count * sizeof(int));
    return entry->count;
  }
  int count = 0;
  for (int i = 0; i < n;) {
    unsigned char c = s[i];
    int k = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
    if (i + k > n)
      return -1;
    int id = k == 1 ? model->ascii[c] : lookup(model, s + i, k);
    if (id >= 0)
      out[count++] = id;
    else
      for (int j = 0; j < k; j++)
        out[count++] = model->bytes[s[i + j]];
    i += k;
  }
  if (count > 64)
    return merge_long(model, out, count);
  int rank[64];
  for (int i = 1; i < count; i++)
    rank[i - 1] = rank_of(model, out[i - 1], out[i]);
  while (count > 1) {
    int best = INT_MAX, index = -1;
    for (int i = 0; i < count - 1; i++)
      if (rank[i] < best) {
        best = rank[i];
        index = i;
      }
    if (index < 0)
      break;
    out[index] = model->merges[best].token;
    memmove(out + index + 1, out + index + 2,
            (count - index - 2) * sizeof(int));
    count--;
    if (index + 1 < count) {
      memmove(rank + index + 1, rank + index + 2,
              (count - index - 2) * sizeof(int));
      rank[index] = rank_of(model, out[index], out[index + 1]);
    }
    if (index)
      rank[index - 1] = rank_of(model, out[index - 1], out[index]);
  }
  if (n <= 30 && count <= 12) {
    entry->length = n;
    entry->count = count;
    memcpy(entry->bytes, s, n);
    memcpy(entry->ids, out, count * sizeof(int));
  }
  return count;
}
static int encode_general(const GemmaModel *model, const unsigned char *s,
                          int n, int *out) {
  int used = 0, start = 0;
  for (int i = 0; i < n; i++) {
    int special_end = i, id = -1;
    if (s[i] == '<') {
      for (int j = i + 1; j < n && j - i < model->longest_special; j++)
        if (s[j] == '>') {
          int v = lookup(model, s + i, j - i + 1);
          if (v >= 0 && model->special[v]) {
            id = v;
            special_end = j + 1;
          }
        }
    }
    if (id >= 0 || (i > start && (s[i] & 0xc0) != 0x80 &&
                    !model->adjacent[s[i - 1]][s[i]])) {
      int count = emit(model, s + start, i - start, out + used);
      if (count < 0)
        return -1;
      used += count;
      start = i;
      if (id >= 0) {
        out[used++] = id;
        start = special_end;
        i = start - 1;
      }
    }
  }
  int count = emit(model, s + start, n - start, out + used);
  return count < 0 ? -1 : used + count;
}
/* Ordinary prose has many independent spans beginning with a space. memchr
 * finds those boundaries in bulk; rare punctuation-heavy or unspaced spans
 * still benefit from the full byte-adjacency splitter. */
static int encode(const GemmaModel *model, const unsigned char *s, int n,
                  int *out) {
  if (memchr(s, '<', n))
    return encode_general(model, s, n, out);
  const unsigned char *end = s + n, *start = s, *at = s + 1;
  int written = 0;
  while (start < end) {
    const unsigned char *next = memchr(at, ' ', end - at);
    if (next && model->adjacent[next[-1]][' ']) {
      at = next + 1;
      continue;
    }
    const unsigned char *stop = next ? next : end;
    int length = (int)(stop - start);
    int count = length <= 30
                    ? emit(model, start, length, out + written)
                    : encode_general(model, start, length, out + written);
    if (count < 0)
      return -1;
    written += count;
    if (!next)
      break;
    start = next;
    at = next + 1;
  }
  return written;
}
int encode_rows(const GemmaModel *model, const unsigned char *text,
                const int *starts, int rows, int *cursor, int *boundaries,
                int *out, int eos) {
  for (; *cursor < rows; (*cursor)++) {
    int i = *cursor, n = starts[i + 1] - starts[i], used = boundaries[i];
    const unsigned char *row = text + starts[i];
    if (!n)
      out[used++] = 0;
    else {
      /* The tokenizer maps spaces to U+2581. Treat a literal U+2581
       * identically before using the raw-byte boundary table. */
      unsigned char *copy = NULL;
      const unsigned char *hit = memchr(row, 0xe2, n);
      while (hit && !marker(hit, n - (int)(hit - row))) {
        int left = n - (int)(hit + 1 - row);
        hit = memchr(hit + 1, 0xe2, left);
      }
      if (hit) {
        copy = malloc(n);
        if (!copy)
          return -1;
        int length = 0;
        for (int j = 0; j < n;) {
          if (marker(row + j, n - j)) {
            copy[length++] = ' ';
            j += 3;
          } else
            copy[length++] = row[j++];
        }
        n = length;
        row = copy;
      }
      int count = encode(model, row, n, out + used);
      free(copy);
      if (count < 0)
        return -1;
      used += count;
      if (eos >= 0)
        out[used++] = eos;
    }
    boundaries[i + 1] = used;
  }
  return 0;
}
