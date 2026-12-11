#include "tekken-bpe.h"
#include <emmintrin.h>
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
/* A piece that is not a short vocabulary token (or longer than 16 bytes), with
 * h = hash_bytes(text, n): the worker cache, then the long-token table, then the
 * launch's shared piece table, then BPE. */
static int emit_rest(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int n, unsigned h,
                     int *output) {
  unsigned slot = h & (CACHE_SLOTS - 1);
  Cached *entry = &worker->cache[slot];
  uint64_t key = n <= 8 ? short_key(text, n) : 0;
  if (entry->length == n && n <= 30 &&
      (n <= 8 ? entry->key == key : !memcmp(worker->cached_bytes[slot], text, n))) {
    if (entry->count == 1) output[0] = entry->id;
    else memcpy(output, worker->cached_ids[slot], entry->count * sizeof(int));
    return entry->count;
  }
  int word = n <= 16 ? -1 : tekken_lookup(table, text, n, h), count = -1;
  SharedPiece *claimed = NULL;
  if (word >= table->special_count) {
    output[0] = word;
    count = 1;
  } else if (n <= SHARED_BYTES) {
    /* Probe a few slots. A claimed but unpublished slot is skipped, never waited on;
     * missing a result only repeats the exact merge below. */
    unsigned mask = (1u << SHARED_BITS) - 1, at = (h >> 11) & mask;
    for (int probe = 0; probe < SHARED_PROBES; ++probe, at = (at + 1) & mask) {
      SharedPiece *slot = &table->shared[at];
      uint32_t seen = atomic_load_explicit(&slot->state, memory_order_acquire);
      if (seen == 2) {
        if (slot->length == n && !memcmp(slot->bytes, text, n)) {
          count = slot->count;
          memcpy(output, slot->ids, count * sizeof(int));
          break;
        }
      } else if (seen == 0) {
        uint32_t empty = 0;
        if (atomic_compare_exchange_strong_explicit(&slot->state, &empty, 1, memory_order_relaxed, memory_order_relaxed))
          claimed = slot;
        break;
      }
    }
  }
  if (count < 0) {
    if (n > 256)
      return merge_long(table, text, n, output);
    for (int i = 0; i < n; i++)
      output[i] = table->special_count + text[i];
    count = merge_short(table, output, n);
    if (claimed) {
      claimed->length = n;
      claimed->count = count;
      memcpy(claimed->bytes, text, n);
      if (count <= SHARED_IDS) memcpy(claimed->ids, output, count * sizeof(int));
      atomic_store_explicit(&claimed->state, count <= SHARED_IDS ? 2 : 3, memory_order_release);
    }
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
static int emit(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int n, int *output) {
  if (!n) return 0;
  if (n <= 16) {
    int id = tekken_find_short(table, text, n);
    if (id >= 0) {
      output[0] = id;
      return 1;
    }
  }
  return emit_rest(table, worker, text, n, hash_bytes(text, n), output);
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

/* Regex piece starts of a 64-byte ASCII window, computed from byte-class masks
 * (bit k describes s[k]) instead of one piece at a time. The window starts at a
 * piece boundary, so the regex sees nothing before s[0]. On ASCII text the
 * Tekken pattern reduces to these rules:
 *   - letters: a piece starts at each letter run and at each lowercase-to-uppercase
 *     step inside one; it takes one space or tab, or one lone punctuation byte that
 *     no space joins, from just before the run (an apostrophe is punctuation: the
 *     pattern has no contraction suffix);
 *   - digits: every digit is a piece;
 *   - punctuation: a run starts a piece, joined by one space before it, and keeps
 *     the newlines and slashes that directly follow it;
 *   - whitespace: a run starts a piece, which ends after its last newline; a
 *     trailing run of blanks before other text leaves its last blank to the next
 *     piece.
 * ascii_end is the scalar statement of the same rules and stays as the fallback.
 * These are the rules of the gpt-oss release's splitter without its contraction
 * pass and with single digits. */
static inline unsigned movemask(__m128i v) { return (unsigned)_mm_movemask_epi8(v); }
static inline __m128i below(__m128i x, char first, char count) {
  return _mm_cmplt_epi8(_mm_add_epi8(x, _mm_set1_epi8((char)(0x80 - first))), _mm_set1_epi8((char)(-128 + count)));
}
/* Positions in run reachable from seeds by moving up through run. */
static inline uint64_t reach(uint64_t seeds, uint64_t run) {
  uint64_t starts = run & ~(run << 1) & ~seeds, gaps = run & ~seeds;
  return run & ~(((gaps + starts) ^ gaps) & gaps);
}
/* The final piece starts of the text s[0, span), span <= 64, with 64 readable
 * bytes at s; `last` when the span ends there. Classification stops at the first
 * non-ASCII byte. Bit 0 is always set. *stop receives where the last final piece
 * ends: the span end when nothing is left undecided, otherwise the last returned
 * start, which may be 0 when no piece in the window is final. */
static uint64_t piece_starts(const unsigned char *s, int span, int last, int *stop) {
  uint64_t letter = 0, lower = 0, digit = 0, space = 0, newline = 0, blank = 0, high = 0;
  for (int k = 0; k < 4; ++k) {
    __m128i x = _mm_loadu_si128((const __m128i *)(s + 16 * k));
    __m128i b = _mm_cmpeq_epi8(x, _mm_set1_epi8(' '));
    int at = 16 * k;
    letter |= (uint64_t)movemask(below(_mm_or_si128(x, _mm_set1_epi8(0x20)), 'a', 26)) << at;
    lower |= (uint64_t)movemask(_mm_slli_epi16(x, 2)) << at;
    digit |= (uint64_t)movemask(below(x, '0', 10)) << at;
    blank |= (uint64_t)movemask(b) << at;
    space |= (uint64_t)movemask(_mm_or_si128(b, below(x, 9, 5))) << at;
    newline |= (uint64_t)movemask(_mm_or_si128(_mm_cmpeq_epi8(x, _mm_set1_epi8('\n')), _mm_cmpeq_epi8(x, _mm_set1_epi8('\r')))) << at;
    high |= (uint64_t)movemask(x) << at;
  }
  high &= span == 64 ? ~UINT64_C(0) : (UINT64_C(1) << span) - 1;
  int n = high ? __builtin_ctzll(high) : span, final = last && !high;
  uint64_t valid = n == 64 ? ~UINT64_C(0) : (UINT64_C(1) << n) - 1;
  letter &= valid, digit &= valid, space &= valid, newline &= valid, blank &= valid;
  lower &= letter;
  uint64_t upper = letter & ~lower, punct = valid & ~(letter | digit | space), blanks = space & ~newline;
  /* Newlines and slashes right after a punctuation run belong to its piece. */
  uint64_t kept = 0, seeds = newline & (punct << 1);
  if (seeds) {
    uint64_t slash = 0;
    for (int k = 0; k < 4; ++k)
      slash |= (uint64_t)movemask(_mm_cmpeq_epi8(_mm_loadu_si128((const __m128i *)(s + 16 * k)), _mm_set1_epi8('/'))) << 16 * k;
    kept = reach(seeds, newline | (slash & valid));
  }
  uint64_t marks = punct & ~kept, white = space & ~kept;
  uint64_t starts = 1;
  /* A punctuation run starts a piece unless a space before it joins it. Such a
   * one-byte run before letters is their prefix, as is a blank. */
  uint64_t lone = marks & ~(marks << 1) & ~(blank << 1);
  uint64_t core = letter & ~(letter << 1);
  uint64_t prefix = (core >> 1) & (blanks | lone);
  starts |= lone | prefix | (core & ~(prefix << 1)) | (upper & (lower << 1));
  starts |= digit;
  /* Whitespace: each run starts a piece; so does the blank run after its last
   * newline, and the last blank before other text. */
  starts |= white & ~(white << 1);
  starts |= blanks & ((valid & ~space) >> 1) & (blanks << 1);
  for (uint64_t after = blanks & ((newline & white) << 1); after; after &= after - 1) {
    int t = __builtin_ctzll(after);
    uint64_t rest = ~blanks >> t;
    int end = rest ? t + __builtin_ctzll(rest) : 64;
    if (end >= 64 || !(newline >> end & 1))
      starts |= UINT64_C(1) << t;
  }
  starts = (starts & valid) | 1;
  if (final) {
    *stop = n;
    return starts;
  }
  /* Past n the text is unknown. A start at or below n - 3 cannot change, except
   * inside the whitespace or punctuation piece that reaches n. */
  int top = n - 1, cut = n - 3;
  if (top >= 0) {
    uint64_t upto = top == 63 ? ~UINT64_C(0) : (UINT64_C(2) << top) - 1;
    if (white >> top & 1) {
      uint64_t gap = ~white & upto;
      int run = gap ? 64 - __builtin_clzll(gap) : 0;
      if (run < cut)
        cut = run;
    } else if ((marks | kept) >> top & 1) {
      int run = 63 - __builtin_clzll(starts & upto);
      if (run < cut)
        cut = run;
    }
  }
  starts &= cut <= 0 ? 1 : cut >= 63 ? ~UINT64_C(0) : (UINT64_C(2) << cut) - 1;
  *stop = 63 - __builtin_clzll(starts);
  return starts;
}

/* Complete ASCII pieces wait in a batch so that their table reads overlap the
 * scan: queue_piece settles one- and two-byte pieces at once and starts the probe
 * of longer ones, and resolve finishes the probes and writes tokens in order. */
/* A window whose first NEAR bytes hold a non-ASCII byte goes to the scalar
 * splitter: the piece that reaches that byte cannot be final, so the window would
 * decide little or nothing. 2.6M of 11.2M windows on the benchmark corpus did. */
enum { NEAR = 12 };

/* Complete ASCII pieces wait in a batch so that their table reads overlap the
 * scan: queue_piece starts the probe of each piece of up to 16 bytes, and
 * resolve finishes the probes and writes tokens in order. */
enum { BATCH = 128 };
/* ids[i] is the token of a one-token piece or one of these markers. */
enum { REST = -1, SHORT_PROBE = -2, MEDIUM_PROBE = -3 };
typedef struct {
  int starts[BATCH], sizes[BATCH], ids[BATCH], count;
  unsigned slots[BATCH];
  uint64_t keys[BATCH];
} Batch;
static inline void queue_piece(const TekkenTables *t, const unsigned char *text, int pos, int n, Batch *batch) {
  int i = batch->count++;
  const unsigned char *p = text + pos;
  batch->starts[i] = pos;
  batch->sizes[i] = n;
  if (n <= 8) {
    uint64_t key = short_key(p, n);
    batch->keys[i] = key;
    batch->slots[i] = short_hash(key, n) & t->short_mask;
    batch->ids[i] = SHORT_PROBE;
    __builtin_prefetch(&t->short_slots[batch->slots[i]]);
  } else if (n <= 16) {
    batch->slots[i] = medium_hash(load64(p), load64(p + n - 8), n) & t->medium_mask;
    batch->ids[i] = MEDIUM_PROBE;
    __builtin_prefetch(&t->medium_slots[batch->slots[i]]);
  } else {
    batch->ids[i] = REST;
  }
}
/* The probe sequences of tekken_find_short, from the slot queue_piece hashed. */
static inline int probe(const TekkenTables *t, const unsigned char *text, const Batch *batch, int i) {
  int n = batch->sizes[i];
  unsigned at = batch->slots[i];
  if (batch->ids[i] == SHORT_PROBE) {
    uint64_t key = batch->keys[i];
    for (;; at = (at + 1) & t->short_mask) {
      const ShortSlot *slot = &t->short_slots[at];
      if (slot->key == key && slot->length == n) return slot->id;
      if (!slot->length) return REST;
    }
  }
  const unsigned char *p = text + batch->starts[i];
  uint64_t head = load64(p), tail = load64(p + n - 8);
  for (;; at = (at + 1) & t->medium_mask) {
    const MediumSlot *slot = &t->medium_slots[at];
    if (slot->head == head && slot->tail == tail && slot->length == n) return slot->id;
    if (!slot->length) return REST;
  }
}
/* Finish the probes, prefetching the cache slots of pieces that are not one
 * short token, then write the batch in order. */
static int resolve(const TekkenTables *t, WorkerCache *worker, const unsigned char *text, Batch *batch, int *out) {
  for (int i = 0; i < batch->count; ++i) {
    if (batch->ids[i] != REST)
      batch->ids[i] = probe(t, text, batch, i);
    if (batch->ids[i] == REST) {
      int n = batch->sizes[i];
      unsigned h = hash_bytes(text + batch->starts[i], n);
      batch->slots[i] = h;
      __builtin_prefetch(&worker->cache[h & (CACHE_SLOTS - 1)]);
      if (n > 8) __builtin_prefetch(worker->cached_bytes[h & (CACHE_SLOTS - 1)]);
      if (n <= SHARED_BYTES) __builtin_prefetch(&t->shared[(h >> 11) & ((1u << SHARED_BITS) - 1)]);
    }
  }
  int used = 0;
  for (int i = 0; i < batch->count; ++i) {
    int id = batch->ids[i];
    if (id >= 0) {
      out[used++] = id;
      continue;
    }
    int tokens = emit_rest(t, worker, text + batch->starts[i], batch->sizes[i], batch->slots[i], out + used);
    if (tokens < 0) return tokens;
    used += tokens;
  }
  batch->count = 0;
  return used;
}
static int encode_span(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int size, int *out,
                       Character *chars) {
  if (!table->ready[0])
    return -2;
  const unsigned char *f = table->classes;
  int used = 0, pos = 0;
  Batch batch;
  batch.count = 0;
  while (pos < size) {
    while (batch.count <= BATCH - 64 && pos < size) {
      /* Final pieces of the next 64 bytes from their class masks; a window that
       * decides nothing falls back to one scalar piece. piece_starts reads 64
       * bytes at s, so a span ending near a page end is copied first. */
      unsigned char copy[80];
      const unsigned char *s = text + pos;
      int left = size - pos, stop;
      if (left < 72 && ((uintptr_t)s & 4095) > 4096 - 72) {
        memset(copy, 0, sizeof copy);
        memcpy(copy, s, left);
        s = copy;
      }
      unsigned near = movemask(_mm_loadu_si128((const __m128i *)s)) & ((1u << (left < NEAR ? left : NEAR)) - 1);
      uint64_t found = near ? (stop = 0) : piece_starts(s, left < 64 ? left : 64, left <= 64, &stop);
      if (stop) {
        int at = 0;
        for (uint64_t rest = found & (found - 1); rest; rest &= rest - 1) {
          int next = __builtin_ctzll(rest);
          queue_piece(table, text, pos + at, next - at, &batch);
          at = next;
        }
        if (stop > at)
          queue_piece(table, text, pos + at, stop - at, &batch);
        pos += stop;
        continue;
      }
      int n = ascii_end(f, text + pos, left);
      if (!n)
        break;
      queue_piece(table, text, pos, n, &batch);
      pos += n;
    }
    if (batch.count) {
      int tokens = resolve(table, worker, text, &batch, out + used);
      if (tokens < 0) return tokens;
      used += tokens;
      continue;
    }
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
    int count = encode_unicode(table, worker, text + pos, end - pos, out + used, chars);
    if (count < 0)
      return count;
    used += count;
    pos = end;
  }
  return used;
}
static int encode(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, int size, int *out,
                  Character *chars) {
  int start = 0, used = 0;
  const __m128i angle = _mm_set1_epi8('<'), square = _mm_set1_epi8('[');
  for (int i = 0; i < size; i++) {
    /* Skip sixteen bytes at a time to the next '<' or '[', the only bytes that
     * open a special token. Loads stay inside the row. */
    while (i + 16 <= size) {
      __m128i x = _mm_loadu_si128((const __m128i *)(text + i));
      unsigned hits = movemask(_mm_or_si128(_mm_cmpeq_epi8(x, angle), _mm_cmpeq_epi8(x, square)));
      if (hits) {
        i += __builtin_ctz(hits);
        break;
      }
      i += 16;
    }
    if (i == size)
      break;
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
static int encode_rows(const TekkenTables *table, WorkerCache *worker, const unsigned char *text, const int32_t *starts, int rows,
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

/* One unit of parallel work: consecutive rows of one Arrow string chunk.
 * text is the chunk's data buffer and starts its absolute row offsets from the
 * block's first row. output is the block's private token region, which holds
 * at most one token per byte plus one per row, so regions never overlap.
 * boundaries receives rows + 1 offsets relative to output. */
typedef struct {
  const unsigned char *text;
  const int32_t *starts;
  int32_t *boundaries, *output;
  int32_t rows, cursor, status, pad;
} Block;

/* Encode the listed blocks on `workers` threads, largest first as `order` lists them.
 * A block resumes at row cursor, whose offset the caller has set (zero when fresh).
 * status is zero for a finished block. Otherwise cursor is the row that stopped it
 * and status the encode_rows code; the caller handles that row and resumes. */
void encode_blocks(const TekkenTables *tables, Block *blocks, const int32_t *order, int count, int workers, int eos) {
  #pragma omp parallel num_threads(workers)
  {
    WorkerCache *worker = calloc(1, sizeof(WorkerCache));
    #pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < count; ++k) {
      Block *b = &blocks[order[k]];
      b->status = worker ? encode_rows(tables, worker, b->text, b->starts, b->rows, &b->cursor, b->boundaries,
                                       b->output, eos)
                         : -1;
    }
    free(worker);
  }
}
