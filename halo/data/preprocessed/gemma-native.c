#include "gemma-tables.h"
#include <stdlib.h>
#ifdef __SSE2__
typedef signed char ByteBlock __attribute__((vector_size(16)));
typedef char MaskBlock __attribute__((vector_size(16)));
#define byte_mask(v) ((unsigned)__builtin_ia32_pmovmskb128((MaskBlock)(v)))
#endif

typedef struct {
  uint64_t key;
  int first, second;
} TinyEntry;
typedef struct {
  uint64_t first, last;
  uint8_t length, count;
  int ids[3];
} ShortEntry;
typedef struct {
  uint8_t length, count, bytes[30];
  int ids[12];
} LongEntry;
typedef struct {
  TinyEntry tiny[32768];
  ShortEntry brief[32768];
  LongEntry large[2048];
} SpanCache;
static _Thread_local SpanCache cache;
static _Thread_local unsigned long long cache_generation;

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

static ShortEntry *short_slot(SpanCache *spans, const unsigned char *s, int n, uint64_t *a,
                              uint64_t *b) {
  span_words(s, n, a, b);
  return &spans->brief[span_hash(*a, *b, n) >> 49];
}
/* Shared multi-token results, keyed exactly like short spans. */
static int find_multi(const GemmaModel *model, uint64_t a, uint64_t b, int n, int *out) {
  uint64_t slot = span_hash(a, b, n);
  for (int probe = 0; probe < MULTI_PROBES; probe++, slot++) {
    MultiEntry *e = &model->multi[slot & model->multi_mask];
    uint32_t meta = atomic_load_explicit(&e->meta, memory_order_acquire);
    if (!meta)
      return 0;
    if (meta != MULTI_BUSY && (int)(meta >> 8) == n && e->first == a && e->last == b) {
      int count = meta & 255;
      memcpy(out, e->ids, count * sizeof(int));
      return count;
    }
  }
  return 0;
}
static void store_multi(const GemmaModel *model, uint64_t a, uint64_t b, int n, const int *ids,
                        int count) {
  uint64_t slot = span_hash(a, b, n);
  for (int probe = 0; probe < MULTI_PROBES; probe++, slot++) {
    MultiEntry *e = &model->multi[slot & model->multi_mask];
    uint32_t empty = 0;
    if (atomic_compare_exchange_strong_explicit(&e->meta, &empty, MULTI_BUSY,
                                                memory_order_acquire, memory_order_relaxed)) {
      e->first = a;
      e->last = b;
      memcpy(e->ids, ids, count * sizeof(int));
      atomic_store_explicit(&e->meta, ((uint32_t)n << 8) | (uint32_t)count, memory_order_release);
      return;
    }
    /* Another worker may have published this span already. */
    if (empty != MULTI_BUSY && (int)(empty >> 8) == n && e->first == a && e->last == b)
      return;
  }
}
/* Length of the well-formed UTF-8 sequence at s (Unicode table 3-7), or -1. Python's decoder
 * rejects exactly the other byte sequences: stray continuation bytes, overlong forms (C0, C1,
 * E0 80-9F, F0 80-8F), surrogates (ED A0-BF), code points past U+10FFFF (F4 90-BF, F5-FF) and
 * truncated sequences. Returning -1 sends the row to the Hugging Face path, which raises on it
 * as stock does. Every non-ASCII byte of a row passes through here before any cache holds its
 * span, because the caches only store spans this function has encoded. */
static int utf8_length(const unsigned char *s, int left) {
  unsigned char c = s[0];
  if (c < 0x80)
    return 1;
  int k = c < 0xc2 ? 0 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : c < 0xf5 ? 4 : 0;
  if (!k || k > left)
    return -1;
  unsigned char lo = c == 0xe0 ? 0xa0 : c == 0xf0 ? 0x90 : 0x80;
  unsigned char hi = c == 0xed ? 0x9f : c == 0xf4 ? 0x8f : 0xbf;
  if (s[1] < lo || s[1] > hi)
    return -1;
  for (int j = 2; j < k; j++)
    if ((s[j] & 0xc0) != 0x80)
      return -1;
  return k;
}
static int merge_span(const GemmaModel *model, const unsigned char *s, int n,
                      int *out) {
  int count = 0, rank[64];
  unsigned high = 0;
  if (n <= 64)
    for (int i = 0; i < n; i++)
      high |= s[i];
  if (n <= 64 && high < 128) {
    for (int i = 0; i < n; i++)
      out[i] = model->ascii[s[i]];
    for (int i = 1; i < n; i++)
      rank[i - 1] = model->ascii_pair[s[i - 1]][s[i]];
    count = n;
  } else {
    for (int i = 0; i < n;) {
      unsigned char c = s[i];
      int k = utf8_length(s + i, n - i);
      if (k < 0)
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

    for (int i = 1; i < count; i++)
      rank[i - 1] = rank_of(model, out[i - 1], out[i]);
  }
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
  return count;
}

/* Merge the lowest-ranked pair, breaking equal ranks by leftmost
 * position. A hit in the vocabulary alone does not establish its BPE encoding.
 */
static int emit(const GemmaModel *model, SpanCache *spans, const unsigned char *s, int n,
                const unsigned char *end, int *out) {
  if (!n)
    return 0;
  if (n == 1 && s[0] < 128) {
    out[0] = model->ascii[s[0]];
    return 1;
  }
  if (n == 2 && (s[0] | s[1]) < 128) {
    int r = model->ascii_pair[s[0]][s[1]];
    if (r != INT_MAX) {
      out[0] = model->merges[r].token;
      return 1;
    }
    out[0] = model->ascii[s[0]];
    out[1] = model->ascii[s[1]];
    return 2;
  }
  TinyEntry *tiny = NULL;
  uint64_t key = 0;
  ShortEntry *brief = NULL;
  LongEntry *large = NULL;
  uint64_t first = 0, last = 0;
  if (n < 8) {
    uint64_t mark = UINT64_C(1) << (8 * n);
    if (end - s >= 8)
      memcpy(&key, s, 8);
    else
      memcpy(&key, s, n);
    key = (key & (mark - 1)) | mark;
    tiny = &spans->tiny[(key * UINT64_C(0x9e3779b97f4a7c15)) >> 49];
    if (tiny->key == key) {
      out[0] = tiny->first;
      if (tiny->second < 0)
        return 1;
      out[1] = tiny->second;
      return 2;
    }
  } else if (n <= 16) {
    brief = short_slot(spans, s, n, &first, &last);
    if (brief->length == n && brief->first == first && brief->last == last) {
      out[0] = brief->ids[0];
      if (brief->count >= 2)
        out[1] = brief->ids[1];
      if (brief->count == 3)
        out[2] = brief->ids[2];
      return brief->count;
    }
  } else if (n <= 30) {
    large = &spans->large[hash_text(s, n) & 2047];
    if (large->length == n && !memcmp(large->bytes, s, n)) {
      memcpy(out, large->ids, large->count * sizeof(int));
      return large->count;
    }
  }
  /* A complete span may equal a vocabulary entry even when ignore_merges
   * is false. Reuse that ID only after an actual BPE encoding of precisely
   * these normalized bytes has produced it on this model. */
  PieceEntry *word = n <= 64 ? find_piece(model, s, n) : NULL;
  int count = 0;
  if (word && atomic_load_explicit(&word->verified, memory_order_relaxed)) {
    out[0] = word->id;
    count = 1;
  } else {
    if (n <= 16) {
      if (!brief)
        span_words(s, n, &first, &last);
      count = find_multi(model, first, last, n, out);
    }
    if (!count) {
      count = merge_span(model, s, n, out);
      if (count < 0)
        return -1;
      if (count == 1 && word && (int)word->id == out[0])
        atomic_store_explicit(&word->verified, 1, memory_order_relaxed);
      else if (count > 1 && count <= 3 && n <= 16)
        store_multi(model, first, last, n, out, count);
    }
  }
  if (tiny && count <= 2) {
    tiny->key = key;
    tiny->first = out[0];
    tiny->second = count == 2 ? out[1] : -1;
  } else if (brief && count <= 3) {
    brief->first = first;
    brief->last = last;
    brief->length = n;
    brief->count = count;
    brief->ids[0] = out[0];
    if (count >= 2)
      brief->ids[1] = out[1];
    if (count == 3)
      brief->ids[2] = out[2];
  } else if (large && count <= 12) {
    large->length = n;
    large->count = count;
    memcpy(large->bytes, s, n);
    memcpy(large->ids, out, count * sizeof(int));
  }
  return count;
}
/* Batch adjacent byte-pair lookups before emitting the spans in order. */
static int ordinary(const GemmaModel *model, SpanCache *spans, const unsigned char *s, int n,
                    int *out) {
  int used = 0, start = 0;
  int i = 1;
  for (; i <= n - 16; i += 16) {
    unsigned cuts = 0;
    unsigned check = 0xffffu;
#ifdef __SSE2__
    /* Skipping a possible cut leaves BPE to process a longer span. Limit
     * those omissions to small spans and require proof for every cut made. */
    if (model->space_after_letter && i - start <= 64) {
      ByteBlock block;
      memcpy(&block, s + i, sizeof(block));
      ByteBlock folded = block | 32;
      unsigned letters = byte_mask((folded >= 'a') & (folded <= 'z'));
      unsigned spaces = byte_mask(block == ' ');
      unsigned previous = s[i - 1];
      unsigned prev_alpha = (letters << 1) | ((previous | 32u) - 'a' < 26u);
      unsigned prev_space = (spaces << 1) | (previous == ' ');
      cuts = spaces & prev_alpha;
      check &= ~(cuts | (letters & (prev_alpha | prev_space)));
    }
#endif
    while (check) {
      unsigned bit = __builtin_ctz(check);
      if (model->boundary[s[i + bit - 1]][s[i + bit]])
        cuts |= 1u << bit;
      check &= check - 1;
    }
    while (cuts) {
      int pos = i + __builtin_ctz(cuts);
      int count = emit(model, spans, s + start, pos - start, s + n, out + used);
      if (count < 0)
        return -1;
      used += count;
      start = pos;
      cuts &= cuts - 1;
    }
  }
  for (; i < n; i++) {
    if (model->boundary[s[i - 1]][s[i]]) {
      int count = emit(model, spans, s + start, i - start, s + n, out + used);
      if (count < 0)
        return -1;
      used += count;
      start = i;
    }
  }
  int count = emit(model, spans, s + start, n - start, s + n, out + used);
  return count < 0 ? -1 : used + count;
}

static int encode(const GemmaModel *model, SpanCache *spans, const unsigned char *s, int n,
                  int *out) {
  int start = 0, used = 0;
  for (int scan = 0; scan < n;) {
    const unsigned char *hit = memchr(s + scan, '<', n - scan);
    if (!hit)
      break;
    int i = (int)(hit - s), id = -1;
    scan = i + 1;
    for (int j = scan; j < n && j - i < model->longest_special; j++) {
      if (s[j] == '>') {
        int token = lookup(model, hit, j - i + 1);
        if (token >= 0 && model->special[token]) {
          id = token;
          scan = j + 1;
        }
      }
    }
    if (id >= 0) {
      int count = ordinary(model, spans, s + start, i - start, out + used);
      if (count < 0)
        return -1;
      used += count;
      out[used++] = id;
      start = scan;
    }
  }
  int count = ordinary(model, spans, s + start, n - start, out + used);
  return count < 0 ? -1 : used + count;
}
int encode_rows(const GemmaModel *model, const unsigned char *text,
                const int *starts, int rows, int *cursor, int *boundaries,
                int *out, int eos) {
  /* A worker's cache only holds spans encoded by the current model. */
  if (cache_generation != model->generation) {
    memset(&cache, 0, sizeof(cache));
    cache_generation = model->generation;
  }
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
      int count = encode(model, &cache, row, n, out + used);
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
