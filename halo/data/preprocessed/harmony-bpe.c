#include "harmony-tables.h"
#include "harmony-unicode.h"

#include <emmintrin.h>



typedef struct {
  int end;
  unsigned char flags, ascii, fold;
} Character;
enum { UPPER = 1, LOWER = 2, SHARED = 4, LETTER = 8, NUMBER = 16, SPACE = 32 };

/* Install every compiled page when the caller's tokenizers version produced them.
 * Returns 1 on success and 0 when the versions differ, leaving pages to set_page. */
int install_unicode(HarmonyTables *tables, const char *source) {
  if (strcmp(source, HARMONY_UNICODE_SOURCE))
    return 0;
  for (unsigned page = 0; page < 0x1100; ++page) {
    unsigned index = harmony_unicode_index[page];
    if (index == 0xffff)
      continue;
    memcpy(tables->pages + page * 256, harmony_unicode_pages[index], 256);
    memcpy(tables->folds + page * 256, harmony_unicode_pages[index] + 256, 256);
    tables->ready[page] = true;
  }
  return 1;
}
/* Whether an installed page equals one derived by the caller. */
int page_matches(const HarmonyTables *tables, unsigned int page, const unsigned char *flags, const unsigned char *fold) {
  return tables->ready[page] && !memcmp(tables->pages + page * 256, flags, 256) &&
         !memcmp(tables->folds + page * 256, fold, 256);
}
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
    return block->present & bit ? tables->common_ranks[rank_slot(tables, block, bit)] - 1 : INT_MAX;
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
/* Start loading the table line that holds a pair's rank. */
static void prefetch_rank(const HarmonyTables *tables, int a, int b) {
  if ((a | b) < 256) return;
  if ((a | b) < COMMON_LIMIT) __builtin_prefetch(rank_block(tables, a, b));
  else __builtin_prefetch(&tables->pair_index[hash_pair(a, b) & tables->pair_mask]);
}
static int merge_short(const HarmonyTables *tables, int *ids, int count) {
  int ranks[256];
  for (int i = 1; i < count; ++i) prefetch_rank(tables, ids[i-1], ids[i]);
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
    if (at) prefetch_rank(tables, ids[at-1], ids[at]);
    if (at+1 < count) prefetch_rank(tables, ids[at], ids[at+1]);
    if (at) ranks[at-1] = rank_of(tables, ids[at-1], ids[at]);
    if (at+1 < count) ranks[at] = rank_of(tables, ids[at], ids[at+1]);
  }
  return count;
}
/* Exact BPE for long pieces in O(n log n), as Hugging Face merges a word: a
 * min-heap of candidate pairs ordered by rank, then position, so equal ranks
 * merge left to right. An entry is stale once either side changed. Symbols
 * form a linked list; a merged right side is marked removed. Returns the
 * token count, or -1 without scratch memory, which sends the row to Hugging Face. */
typedef struct { int rank, pos, left, right; } Candidate;
static bool before(Candidate a, Candidate b) { return a.rank < b.rank || (a.rank == b.rank && a.pos < b.pos); }
static void push(Candidate *heap, int *size, Candidate item) {
  int at = (*size)++;
  while (at && before(item, heap[(at - 1) / 2])) {
    heap[at] = heap[(at - 1) / 2];
    at = (at - 1) / 2;
  }
  heap[at] = item;
}
static Candidate pop(Candidate *heap, int *size) {
  Candidate top = heap[0], last = heap[--*size];
  int at = 0;
  for (;;) {
    int child = 2 * at + 1;
    if (child >= *size) break;
    if (child + 1 < *size && before(heap[child + 1], heap[child])) ++child;
    if (!before(heap[child], last)) break;
    heap[at] = heap[child];
    at = child;
  }
  if (*size) heap[at] = last;
  return top;
}
static void offer(const HarmonyTables *tables, Candidate *heap, int *size, const int *ids, int pos, int next) {
  int rank = rank_of(tables, ids[pos], ids[next]);
  if (rank != INT_MAX) push(heap, size, (Candidate){rank, pos, ids[pos], ids[next]});
}
static int merge_long(const HarmonyTables *tables, int *ids, int count) {
  /* Each merge adds at most two candidates, so 3 * count bounds the heap. */
  int *next = malloc((size_t)count * sizeof(int));
  int *prev = malloc((size_t)count * sizeof(int));
  Candidate *heap = malloc((size_t)3 * count * sizeof(Candidate));
  if (!next || !prev || !heap) {
    free(next);
    free(prev);
    free(heap);
    return -1;
  }
  int size = 0;
  for (int i = 0; i < count; ++i) {
    prev[i] = i - 1;
    next[i] = i + 1 < count ? i + 1 : -1;
  }
  for (int i = 0; i + 1 < count; ++i) offer(tables, heap, &size, ids, i, i + 1);
  while (size) {
    Candidate c = pop(heap, &size);
    int right = next[c.pos];
    if (ids[c.pos] != c.left || right < 0 || ids[right] != c.right) continue;
    ids[c.pos] = tables->merge_outputs[c.rank];
    ids[right] = -1;
    next[c.pos] = next[right];
    if (next[right] >= 0) prev[next[right]] = c.pos;
    if (prev[c.pos] >= 0) offer(tables, heap, &size, ids, prev[c.pos], c.pos);
    if (next[c.pos] >= 0) offer(tables, heap, &size, ids, c.pos, next[c.pos]);
  }
  int used = 0;
  for (int i = 0; i >= 0; i = next[i]) ids[used++] = ids[i];
  free(next);
  free(prev);
  free(heap);
  return used;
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
static int emit_rest(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, int n, int *output);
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

  if (n <= 16) {
    int id = probe_piece(tables, text, n);
    if (id >= 0) {
      output[0] = id;
      return 1;
    }
  }
  return emit_rest(tables, worker, text, n, output);
}
/* A piece of three or more bytes that is not a whole 3-16 byte vocabulary entry. */
static int emit_rest(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, int n, int *output) {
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
  int word = n > 16 ? lookup_key(tables, text, n, key, h) : -1, count = -1;
  SharedPiece *claimed = NULL;
  if (word >= 0) {
    output[0] = word;
    count = 1;
  } else if (n <= SHARED_BYTES) {
    /* Probe a few slots. A claimed but unpublished slot is skipped, never waited on;
     * missing a result only repeats the exact merge below. */
    unsigned mask = (1u << SHARED_BITS) - 1, at = (h >> 11) & mask;
    for (int probe = 0; probe < SHARED_PROBES; ++probe, at = (at + 1) & mask) {
      SharedPiece *slot = &tables->shared[at];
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
    for (int i = 0; i < n; i++)
      output[i] = tables->byte_ids[text[i]];
    count = n <= 64 ? merge_short(tables, output, n) : merge_long(tables, output, n);
    if (claimed) {
      claimed->length = n;
      claimed->count = count;
      memcpy(claimed->bytes, text, n);
      if (count <= SHARED_IDS) memcpy(claimed->ids, output, count * sizeof(int));
      atomic_store_explicit(&claimed->state, count <= SHARED_IDS ? 2 : 3, memory_order_release);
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

/* The end of an ASCII uppercase run starting at i followed by a lowercase run,
 * within n bytes. One 16-byte SSE2 load classifies a window when the load stays
 * inside the span or inside one page; a run that fills the window continues byte
 * by byte. Equivalent to the two scalar loops it replaces. */
static inline int letters_end(const unsigned char *s, int i, int n) {
  int avail = n - i;
  if (avail >= 16 || ((uintptr_t)(s + i) & 4095) <= 4096 - 16) {
    __m128i x = _mm_loadu_si128((const __m128i *)(s + i));
    unsigned valid = avail >= 16 ? 0xffffu : (1u << avail) - 1;
    unsigned upper = valid & (unsigned)_mm_movemask_epi8(
                                 _mm_cmplt_epi8(_mm_add_epi8(x, _mm_set1_epi8(0x80 - 'A')), _mm_set1_epi8(-128 + 26)));
    unsigned lower = valid & (unsigned)_mm_movemask_epi8(
                                 _mm_cmplt_epi8(_mm_add_epi8(x, _mm_set1_epi8(0x80 - 'a')), _mm_set1_epi8(-128 + 26)));
    int u = __builtin_ctz(~upper);
    int l = __builtin_ctz(~(lower >> u));
    if (u + l < 16) return i + u + l;
    i += 16;
    if (!l)
      while (i < n && (unsigned)(s[i] - 'A') < 26) ++i;
  } else {
    while (i < n && (unsigned)(s[i] - 'A') < 26) ++i;
  }
  while (i < n && (unsigned)(s[i] - 'a') < 26) ++i;
  return i;
}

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
  int i = letters_end(s, word, n);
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

/* Regex piece starts of a 64-byte ASCII window, computed from byte-class masks
 * (bit k describes s[k]) instead of one piece at a time. The window starts at a
 * piece boundary, so the regex sees nothing before s[0]. On ASCII text the
 * Harmony pattern reduces to these rules:
 *   - letters: a piece starts at each letter run and at each lowercase-to-uppercase
 *     step inside one; it takes one space or tab, or one lone punctuation byte that
 *     no space joins, from just before the run; an apostrophe contraction
 *     ('s 't 'm 'd 're 've 'll, any case) right after the run belongs to it;
 *   - digits: groups of three from the start of each run;
 *   - punctuation: a run starts a piece, joined by one space before it, and keeps
 *     the newlines and slashes that directly follow it;
 *   - whitespace: a run starts a piece, which ends after its last newline; a
 *     trailing run of blanks before other text leaves its last blank to the next
 *     piece.
 * ascii_end is the scalar statement of the same rules and stays as the fallback. */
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
  for (uint64_t group = digit & ~(digit << 1), three = digit & (digit << 1) & (digit << 2); group;
       group = (group << 3) & three)
    starts |= group;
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
  /* An apostrophe right after a contraction follows no word, so it starts the
   * next piece instead: contractions are taken in order. */
  for (uint64_t apostrophe = punct & (letter << 1) & (letter >> 1), after = 64; apostrophe; apostrophe &= apostrophe - 1) {
    int e = __builtin_ctzll(apostrophe), f = 0;
    if (s[e] == '\'' && e != (int)after) {
      unsigned a = s[e + 1] | 32u;
      if (a == 's' || a == 't' || a == 'm' || a == 'd')
        f = e + 2;
      else if (e + 2 < n && letter >> (e + 2) & 1) {
        unsigned b = s[e + 2] | 32u;
        if (((a == 'r' || a == 'v') && b == 'e') || (a == 'l' && b == 'l'))
          f = e + 3;
      }
    }
    if (f) {
      starts &= ~(((UINT64_C(1) << (f - e)) - 1) << e);
      if (f < 64)
        starts |= UINT64_C(1) << f;
      after = f;
    }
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
enum { BATCH = 128 };
/* ids[i] is the token of a one-token piece or one of these markers. */
enum { REST = -1, SHORT_PROBE = -2, MEDIUM_PROBE = -3, TWO_BYTES = -4 };
typedef struct {
  int starts[BATCH], sizes[BATCH], ids[BATCH], probes[BATCH], count, waiting;
  unsigned slots[BATCH];
  uint64_t keys[BATCH];
} Batch;
/* Table fields the hot loop reads, copied once so that stores into the batch
 * cannot force reloads. */
typedef struct {
  const ShortSlot *shorts;
  const MediumSlot *mediums;
  const int *byte_ids, *two_byte_ids;
  unsigned short_mask, medium_mask;
} Tables;
/* Queue the n-byte piece at text + pos. first8 holds its first eight bytes, or
 * all of them followed by anything when it is shorter. */
static inline void queue_piece(const Tables *t, const unsigned char *text, int pos, int n, uint64_t first8, Batch *batch) {
  int i = batch->count++;
  batch->starts[i] = pos;
  batch->sizes[i] = n;
  if (n == 1) {
    batch->ids[i] = t->byte_ids[first8 & 255];
    return;
  }
  if (n == 2) {
    int word = t->two_byte_ids[((first8 & 255) << 8) | (first8 >> 8 & 255)];
    batch->ids[i] = word ? word - 1 : TWO_BYTES;
    return;
  }
  batch->probes[batch->waiting++] = i;
  if (n <= 8) {
    uint64_t key = first8 & (~UINT64_C(0) >> (64 - 8 * n));
    batch->keys[i] = key;
    batch->slots[i] = short_hash(key, n) & t->short_mask;
    batch->ids[i] = SHORT_PROBE;
    __builtin_prefetch(&t->shorts[batch->slots[i]]);
  } else if (n <= 16) {
    uint64_t tail;
    memcpy(&tail, text + pos + n - 8, 8);
    batch->slots[i] = medium_hash(first8, tail, n) & t->medium_mask;
    batch->ids[i] = MEDIUM_PROBE;
    __builtin_prefetch(&t->mediums[batch->slots[i]]);
  } else {
    batch->ids[i] = REST;
  }
}
/* The single vocabulary token of a queued 3-16 byte piece, or REST. */
static inline int probe(const Tables *tables, const unsigned char *text, const Batch *batch, int i) {
  int n = batch->sizes[i];
  unsigned at = batch->slots[i];
  if (batch->ids[i] == SHORT_PROBE) {
    uint64_t key = batch->keys[i];
    for (;; at = (at + 1) & tables->short_mask) {
      const ShortSlot *slot = &tables->shorts[at];
      if (!slot->entry) return REST;
      if (slot->key == key && slot->size == n) return slot->entry - 1;
    }
  }
  const unsigned char *p = text + batch->starts[i];
  uint64_t head, tail;
  memcpy(&head, p, 8);
  memcpy(&tail, p + n - 8, 8);
  for (;; at = (at + 1) & tables->medium_mask) {
    const MediumSlot *slot = &tables->mediums[at];
    if (!slot->entry) return REST;
    if (slot->head == head && slot->tail == tail && slot->size == n) return slot->entry - 1;
  }
}
/* Finish the probes, prefetching the result caches of pieces that are not one
 * token, then write the batch in order. */
static int resolve(const HarmonyTables *tables, const Tables *t, WorkerCache *worker, const unsigned char *text, Batch *batch,
                   int *out) {
  for (int k = 0; k < batch->waiting; ++k) {
    int i = batch->probes[k];
    if (batch->ids[i] != REST)
      batch->ids[i] = probe(t, text, batch, i);
    if (batch->ids[i] == REST) {
      const unsigned char *p = text + batch->starts[i];
      int n = batch->sizes[i];
      unsigned h = word_hash(word_key(p, n), n);
      __builtin_prefetch(&worker->cache[h & 16383]);
      if (n > 8) __builtin_prefetch(&worker->tails[h & 16383]);
      __builtin_prefetch(&tables->shared[(h >> 11) & ((1u << SHARED_BITS) - 1)]);
    }
  }
  int used = 0;
  for (int i = 0; i < batch->count; ++i) {
    int id = batch->ids[i];
    if (id >= 0) {
      out[used++] = id;
      continue;
    }
    const unsigned char *p = text + batch->starts[i];
    if (id == TWO_BYTES) {
      out[used++] = t->byte_ids[p[0]];
      out[used++] = t->byte_ids[p[1]];
      continue;
    }
    int tokens = emit_rest(tables, worker, p, batch->sizes[i], out + used);
    if (tokens < 0) return tokens;
    used += tokens;
  }
  batch->count = batch->waiting = 0;
  return used;
}
static int encode_span(const HarmonyTables *tables, WorkerCache *worker, const unsigned char *text, int size, int *out, Character *chars) {
  int used = 0, pos = 0;
  const Tables t = {tables->shorts, tables->mediums, tables->byte_ids, tables->two_byte_ids, tables->short_mask, tables->medium_mask};
  Batch batch;
  batch.count = batch.waiting = 0;
  while (pos < size) {
    while (batch.count <= BATCH - 64 && pos < size) {
      /* Final pieces of the next 64 bytes from their class masks; a window that
       * decides nothing falls back to one scalar piece. Keys of pieces that end
       * in the window load eight bytes from it, so 72 bytes must be readable. */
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
          uint64_t first8;
          memcpy(&first8, s + at, 8);
          queue_piece(&t, text, pos + at, next - at, first8, &batch);
          at = next;
        }
        if (stop > at) {
          uint64_t first8;
          memcpy(&first8, s + at, 8);
          queue_piece(&t, text, pos + at, stop - at, first8, &batch);
        }
        pos += stop;
        continue;
      }
      int n = ascii_end(text + pos, left);
      if (!n)
        break;
      queue_piece(&t, text, pos, n, load_short(text + pos, n < 8 ? n : 8), &batch);
      pos += n;
    }
    if (batch.count) {
      int tokens = resolve(tables, &t, worker, text, &batch, out + used);
      if (tokens < 0) return tokens;
      used += tokens;
      continue;
    }
    int count, n;
    {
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
void encode_blocks(const HarmonyTables *tables, Block *blocks, const int32_t *order, int count, int workers, int eos) {
  #pragma omp parallel num_threads(workers)
  {
    WorkerCache *worker = big_zalloc(sizeof(WorkerCache));
    #pragma omp for schedule(dynamic, 1)
    for (int k = 0; k < count; ++k) {
      Block *b = &blocks[order[k]];
      b->status = worker ? encode_rows(tables, worker, b->text, b->starts, b->rows, &b->cursor, b->boundaries,
                                       b->output, eos)
                         : -1;
    }
    big_free(worker);
  }
}

/* Make each chunk's tokens contiguous after its first block and write its row offsets.
 * Chunk c owns blocks [first[c], first[c + 1]). Within a chunk every block moves down
 * in order, so a move only overwrites tokens already moved or a gap. offsets[c] points
 * at room for the chunk's rows + 1 offsets. Returns nothing; counts follow from offsets. */
void compact_chunks(const Block *blocks, const int32_t *first, int chunks, int32_t **offsets, int workers) {
  #pragma omp parallel for num_threads(workers) schedule(dynamic, 1)
  for (int c = 0; c < chunks; ++c) {
    int32_t *dest = blocks[first[c]].output, *rows = offsets[c];
    int32_t used = 0, row = 0;
    rows[0] = 0;
    for (int k = first[c]; k < first[c + 1]; ++k) {
      const Block *b = &blocks[k];
      int32_t count = b->boundaries[b->rows];
      if (b->output != dest + used)
        memmove(dest + used, b->output, (size_t)count * sizeof(*dest));
      for (int i = 1; i <= b->rows; ++i)
        rows[row + i] = used + b->boundaries[i];
      row += b->rows;
      used += count;
    }
  }
}
