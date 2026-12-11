#define _DEFAULT_SOURCE
/* Read the two large tables directly into packed string buffers. Metadata
 * stays with the JSON parser. Unsupported spellings or table layouts use HF. */
#include <emmintrin.h>
#include <limits.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

typedef struct {
  unsigned char *text;
  int32_t *offsets;
  int count, capacity, bytes, end;
} Strings;

/* tokenizer.json indents every merge, so about two thirds of the merges array
 * is whitespace. Runs are skipped 16 bytes at a time with SSE2 compares. */
static void whitespace(const unsigned char **p, const unsigned char *end) {
  const unsigned char *q = *p;
  while (end - q >= 16) {
    __m128i v = _mm_loadu_si128((const __m128i *)q);
    __m128i blank = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, _mm_set1_epi8(' ')), _mm_cmpeq_epi8(v, _mm_set1_epi8('\n'))),
                                 _mm_or_si128(_mm_cmpeq_epi8(v, _mm_set1_epi8('\t')), _mm_cmpeq_epi8(v, _mm_set1_epi8('\r'))));
    unsigned other = ~(unsigned)_mm_movemask_epi8(blank) & 0xffff;
    if (other) {
      *p = q + __builtin_ctz(other);
      return;
    }
    q += 16;
  }
  while (q < end && (*q == ' ' || *q == '\n' || *q == '\t' || *q == '\r')) ++q;
  *p = q;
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
  for (;;) {
    /* Copy 16 bytes at a time up to the next quote, backslash or control byte, which the scalar step below
     * handles. Output never runs ahead of input, and the text buffer is as long as the input after start,
     * so the 16-byte store stays inside it whenever 16 input bytes remain. */
    while (end - *p >= 16) {
      __m128i v = _mm_loadu_si128((const __m128i *)*p);
      __m128i control = _mm_cmpeq_epi8(_mm_min_epu8(v, _mm_set1_epi8(31)), v);
      __m128i stop = _mm_or_si128(_mm_or_si128(_mm_cmpeq_epi8(v, _mm_set1_epi8('"')), _mm_cmpeq_epi8(v, _mm_set1_epi8('\\'))), control);
      unsigned mask = (unsigned)_mm_movemask_epi8(stop);
      _mm_storeu_si128((__m128i *)(s->text + s->bytes), v);
      if (!mask) {
        *p += 16;
        s->bytes += 16;
        continue;
      }
      *p += __builtin_ctz(mask);
      s->bytes += __builtin_ctz(mask);
      break;
    }
    if (*p == end)
      return 0;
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

/* One thread's share of the merges array for read_merges. A range starts at the '[' of a pair and reads whole
 * pairs until the next pair would start at or after stop_at; next is where that pair starts. */
typedef struct {
  const unsigned char *begin, *stop_at, *end, *next;
  Strings s;
  int more, failed;
} MergeRange;

static void *read_range(void *arg) {
  MergeRange *m = arg;
  const unsigned char *p = m->begin, *end = m->end;
  m->s.capacity = 1024;
  m->s.offsets = malloc(m->s.capacity * sizeof(*m->s.offsets));
  /* string() may store 16 bytes past its output, which never runs ahead of the input read from begin. */
  m->s.text = malloc((size_t)(end - p));
  if (!m->s.offsets || !m->s.text) {
    m->failed = 1;
    return NULL;
  }
  m->s.offsets[0] = 0;
  for (;;) {
    if (!take(&p, end, '[') || !string(&p, end, &m->s) || !take(&p, end, ',') || !string(&p, end, &m->s) ||
        !take(&p, end, ']')) {
      m->failed = 1;
      return NULL;
    }
    m->more = take(&p, end, ',');
    if (!m->more) break;
    whitespace(&p, end);
    if (p >= m->stop_at) break;
  }
  m->next = p;
  return NULL;
}

/* The first position at or after from that looks like the '[' opening a pair: ']' ',' '[' '"' with optional
 * whitespace. The same bytes can occur inside a symbol, so this is only a guess that read_merges verifies. */
static const unsigned char *guess_pair(const unsigned char *from, const unsigned char *end) {
  while (from < end && (from = memchr(from, ']', (size_t)(end - from))) != NULL) {
    const unsigned char *at = from + 1;
    if (take(&at, end, ',')) {
      const unsigned char *open = at;
      whitespace(&open, end);
      const unsigned char *quote = open;
      if (take(&quote, end, '[') && (whitespace(&quote, end), quote < end && *quote == '"'))
        return open;
    }
    from++;
  }
  return NULL;
}

/* read_strings for the merges array (merges = 1), split across up to `threads` threads at guessed pair
 * boundaries. The split is kept only when each range ends exactly where the next begins and the last range
 * reaches the closing bracket; the result is then the same Strings that read_strings builds. Any other outcome
 * reads the array serially with read_strings, so acceptance never differs. */
int read_merges(const unsigned char *raw, int size, int start, int threads, Strings *s) {
  if (threads > 8) threads = 8;
  if (!raw || !s || start < 0 || start >= size || threads < 2) return read_strings(raw, size, start, 1, s);
  const unsigned char *p = raw + start, *end = raw + size;
  if (!take(&p, end, '[')) return 0;
  whitespace(&p, end);
  if (p == end || *p != '[') return read_strings(raw, size, start, 1, s);
  /* Range t starts at cuts[t]; the guesses rise with t, and one that finds no later pair ends the list. */
  const unsigned char *cuts[8] = {p};
  int count = 1;
  for (int t = 1; t < threads; t++) {
    const unsigned char *guess = guess_pair(raw + start + (size_t)(size - start) * t / threads, end);
    if (!guess) break;
    if (guess > cuts[count - 1]) cuts[count++] = guess;
  }
  if (count < 2) return read_strings(raw, size, start, 1, s);
  MergeRange ranges[8];
  memset(ranges, 0, sizeof(ranges));
  for (int t = 0; t < count; t++) {
    ranges[t].begin = cuts[t];
    ranges[t].stop_at = t + 1 < count ? cuts[t + 1] : end;
    ranges[t].end = end;
  }
  pthread_t ids[8];
  int started[8] = {0};
  for (int t = 1; t < count; t++) started[t] = pthread_create(&ids[t], NULL, read_range, &ranges[t]) == 0;
  read_range(&ranges[0]);
  for (int t = 1; t < count; t++) {
    if (started[t]) pthread_join(ids[t], NULL);
    else read_range(&ranges[t]);
  }
  int ok = 1;
  int64_t strings = 0, bytes = 0;
  for (int t = 0; t < count && ok; t++) {
    MergeRange *m = &ranges[t];
    int last = t + 1 == count;
    ok = !m->failed && (last ? !m->more : m->more && m->next == ranges[t + 1].begin);
    strings += m->s.count;
    bytes += m->s.bytes;
  }
  const unsigned char *close = ok ? ranges[count - 1].next : NULL;
  ok = ok && take(&close, end, ']') && strings + 1 <= INT_MAX && bytes <= INT_MAX;
  if (ok) {
    s->capacity = (int)strings + 1;
    s->offsets = malloc((size_t)s->capacity * sizeof(*s->offsets));
    s->text = malloc((size_t)(size - start));
    ok = s->offsets && s->text;
  }
  if (ok) {
    s->offsets[0] = 0;
    for (int t = 0; t < count; t++) {
      MergeRange *m = &ranges[t];
      memcpy(s->text + s->bytes, m->s.text, (size_t)m->s.bytes);
      for (int i = 1; i <= m->s.count; i++) s->offsets[s->count + i] = s->bytes + m->s.offsets[i];
      s->count += m->s.count;
      s->bytes += m->s.bytes;
    }
    s->end = (int)(close - raw);
  }
  for (int t = 0; t < count; t++) release_strings(&ranges[t].s);
  if (ok) return 1;
  release_strings(s);
  return read_strings(raw, size, start, 1, s);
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
/* ByteLevel spellings are unique and concatenate without a separator. Resolve
 * merges in symbol space while the encoder builds its decoded byte tables.
 * A match always checks the whole string. The byte builder validates that
 * every vocabulary entry really belongs to the ByteLevel alphabet. */
typedef struct {
  const unsigned char *text;
  const int32_t *offsets;
  int32_t *slots;
  unsigned mask;
} Symbols;
static inline unsigned symbol_hash(const unsigned char *s, int n) {
  return n <= 8 ? short_hash(short_key(s, n), n) : medium_hash(load64(s), load64(s + n - 8), n);
}
static int symbol_id(const Symbols *v, const unsigned char *s, int n) {
  for (unsigned at = symbol_hash(s, n) & v->mask; v->slots[at]; at = (at + 1) & v->mask) {
    int id = v->slots[at] - 1;
    if (v->offsets[id + 1] - v->offsets[id] == n && !memcmp(v->text + v->offsets[id], s, n))
      return id;
  }
  return -1;
}
enum { MERGE_THREADS = 8 };
typedef struct {
  TekkenTables *table;
  const Symbols *vocab;
  const unsigned char *parts;
  const int32_t *part_offsets;
  int32_t *merge_data;
  int begin, end, status;
} MergeJob;
static void *resolve_merges(void *argument) {
  MergeJob *job = argument;
  TekkenTables *table = job->table;
  int i = job->begin;
  for (; i < job->end; i++) {
    int p = 2 * i;
    const unsigned char *pair = job->parts + job->part_offsets[p];
    int a = job->part_offsets[p + 1] - job->part_offsets[p];
    int b = job->part_offsets[p + 2] - job->part_offsets[p + 1];
    int left = symbol_id(job->vocab, pair, a);
    int right = symbol_id(job->vocab, pair + a, b);
    int merged = symbol_id(job->vocab, pair, a + b);
    if (left < 0 || right < 0 || merged < 0)
      break;
    job->merge_data[3 * i] = left;
    job->merge_data[3 * i + 1] = right;
    job->merge_data[3 * i + 2] = merged;
    uint64_t key = (uint64_t)left | (uint64_t)right << 21, seen = 0;
    unsigned at = hash_pair(left, right) & table->pair_mask;
    while (!__atomic_compare_exchange_n(&table->pair_slots[at], &seen, key | (uint64_t)(i + 1) << 42, 0,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
      if ((seen & ((1ull << 42) - 1)) == key)
        break;
      seen = 0;
      at = (at + 1) & table->pair_mask;
    }
    if (seen)
      break;
    /* Only the winner of the pair insertion writes this byte rank. */
    unsigned x = left - table->special_count, y = right - table->special_count;
    if ((x | y) < 256)
      table->byte_ranks[x << 8 | y] = i;
  }
  job->status = i == job->end ? 0 : -1;
  return NULL;
}
/* The shared piece table is 128 MiB of address space that a launch touches only
 * where pieces land, so it comes from an anonymous mapping (zero pages, faulted in
 * on first write) on 2 MiB boundaries with transparent huge pages requested. A
 * header before the returned block records the mapping for shared_free. */
static void *shared_zalloc(size_t bytes) {
  const size_t huge = (size_t)2 << 20;
  size_t size = bytes + 64 + huge;
  unsigned char *map = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (map == MAP_FAILED) return NULL;
  unsigned char *base = (unsigned char *)(((uintptr_t)map + huge - 1) & ~(uintptr_t)(huge - 1));
  madvise(base, size - (size_t)(base - map), MADV_HUGEPAGE);
  ((size_t *)base)[0] = (size_t)(uintptr_t)map;
  ((size_t *)base)[1] = size;
  return base + 64;
}
static void shared_free(void *p) {
  if (!p) return;
  size_t *header = (size_t *)((unsigned char *)p - 64);
  munmap((void *)(uintptr_t)header[0], header[1]);
}
void release_tables(TekkenTables *table) {
  shared_free(table->shared);
  free(table->short_slots);
  free(table->medium_slots);
  free(table->words);
  free(table->pair_slots);
  free(table->byte_ranks);
  free((void *)table->pairs);
  free((void *)table->vocab_bytes);
  free((void *)table->vocab_offsets);
  free(table);
}
/* Ordinary tokens of up to 16 bytes, keyed by their bytes. */
static int build_short_tables(TekkenTables *table, int first, int total) {
  table->short_mask = (1u << 18) - 1;
  table->medium_mask = (1u << 16) - 1;
  table->short_slots = calloc(table->short_mask + 1, sizeof(ShortSlot));
  table->medium_slots = calloc(table->medium_mask + 1, sizeof(MediumSlot));
  if (!table->short_slots || !table->medium_slots)
    return -1;
  int shorts = 0, mediums = 0;
  for (int id = first; id < total; id++) {
    const unsigned char *s = table->vocab_bytes + table->vocab_offsets[id];
    int n = table->vocab_offsets[id + 1] - table->vocab_offsets[id];
    if (n <= 8) {
      if (++shorts > (int)(table->short_mask / 2))
        return -1;
      uint64_t key = short_key(s, n);
      unsigned at = short_hash(key, n) & table->short_mask;
      while (table->short_slots[at].length) {
        const ShortSlot *slot = &table->short_slots[at];
        if (slot->key == key && slot->length == n)
          return -1;
        at = (at + 1) & table->short_mask;
      }
      table->short_slots[at] = (ShortSlot){key, id, n};
    } else if (n <= 16) {
      if (++mediums > (int)(table->medium_mask / 2))
        return -1;
      uint64_t head = load64(s), tail = load64(s + n - 8);
      unsigned at = medium_hash(head, tail, n) & table->medium_mask;
      while (table->medium_slots[at].length) {
        const MediumSlot *slot = &table->medium_slots[at];
        if (slot->head == head && slot->tail == tail && slot->length == n)
          return -1;
        at = (at + 1) & table->medium_mask;
      }
      table->medium_slots[at] = (MediumSlot){head, tail, id, n};
    }
  }
  return 0;
}
static int build_vocabulary(TekkenTables *table, const unsigned char *symbols, const int32_t *offsets,
                            int total, int first, unsigned char *raw, int32_t *ends) {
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
      if (length > 1 && (text[0] == '<' || text[0] == '['))
        table->opens[text[0] == '['][text[1]] = 1;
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
    /* The encoder only consults words for special tokens and long pieces.
     * The short tables below reject duplicate ordinary tokens. */
    if (id < first || length > 16) {
      unsigned at = hash_bytes(raw + held, length) & table->word_mask;
      while (table->words[at]) {
        int previous = table->words[at] - 1;
        if (ends[previous + 1] - ends[previous] == length &&
            !memcmp(raw + ends[previous], raw + held, length))
          return -1;
        at = (at + 1) & table->word_mask;
      }
      table->words[at] = id + 1;
    }
    held += length;
    ends[id + 1] = held;
  }
  if (build_short_tables(table, first, total))
    return -1;
  for (int i = 0; i < first; ++i) {
    int length = ends[i + 1] - ends[i];
    if (length <= 16 && tekken_find_short(table, raw + ends[i], length) >= 0)
      return -1;
  }
  return 0;
}

static int setup(TekkenTables *table, const unsigned char *symbols, const int32_t *offsets, int total,
          int first, const unsigned char *parts, const int32_t *part_offsets,
          int num_merges, int max_workers) {
  if (!symbols || !offsets || first < 0 || total < 256 ||
      first > total - 256 || total > 0x200000 || num_merges < 0 ||
      num_merges > 0x3ffffe || max_workers < 1)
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
  table->pair_slots = calloc(table->pair_mask + 1, sizeof(*table->pair_slots));
  table->byte_ranks = malloc(65536 * sizeof(*table->byte_ranks));
  if (!table->words || !table->pair_slots || !table->byte_ranks || !raw || !ends || !merge_data)
    return -1;
  for (int i = 0; i < 65536; i++)
    table->byte_ranks[i] = INT_MAX;
  Symbols vocab = {symbols, offsets, calloc(table->word_mask + 1, sizeof(int32_t)), table->word_mask};
  if (!vocab.slots)
    return -1;
  for (int id = first; id < total; ++id) {
    unsigned at = symbol_hash(symbols + offsets[id], offsets[id + 1] - offsets[id]) & vocab.mask;
    while (vocab.slots[at])
      at = (at + 1) & vocab.mask;
    vocab.slots[at] = id + 1;
  }
  /* Merges resolve in parallel: every lookup reads the finished vocabulary,
   * each merge writes only its own row, and pair slots are claimed with a
   * compare-and-swap, so a slot's final position may vary but its content
   * cannot. A duplicate pair fails the build as in a serial pass. */
  MergeJob jobs[MERGE_THREADS];
  pthread_t threads[MERGE_THREADS];
  int workers = num_merges / 8192 + 1, started = 0, failed = 0;
  if (workers > MERGE_THREADS)
    workers = MERGE_THREADS;
  if (workers > max_workers)
    workers = max_workers;
  for (int w = 0; w < workers; w++)
    jobs[w] = (MergeJob){table, &vocab, parts, part_offsets, merge_data,
                         (int)((long long)num_merges * w / workers), (int)((long long)num_merges * (w + 1) / workers), -1};
  for (int w = 0; w < workers; w++)
    if (pthread_create(&threads[w], NULL, resolve_merges, &jobs[w]) == 0)
      started |= 1 << w;
  /* The whole-token tables need only the vocabulary; build them meanwhile.
   * A worker that could not start runs here afterwards. */
  int vocab_failed = build_vocabulary(table, symbols, offsets, total, first, raw, ends);
  for (int w = 0; w < workers; w++)
    if (!(started & (1 << w)))
      resolve_merges(&jobs[w]);
  for (int w = 0; w < workers; w++) {
    if (started & (1 << w))
      pthread_join(threads[w], NULL);
    failed |= jobs[w].status;
  }
  free(vocab.slots);
  if (failed || vocab_failed)
    return -1;
  return 0;
}

TekkenTables *build_tables(const unsigned char *symbols, const int32_t *offsets, int total,
                           int first, const unsigned char *parts, const int32_t *part_offsets,
                           int num_merges, int max_workers) {
  TekkenTables *table = calloc(1, sizeof(*table));
  if (table && !(table->shared = shared_zalloc(((size_t)1 << SHARED_BITS) * sizeof(SharedPiece)))) {
    release_tables(table);
    return NULL;
  }
  if (table && setup(table, symbols, offsets, total, first, parts, part_offsets, num_merges, max_workers)) {
    release_tables(table);
    return NULL;
  }
  return table;
}
