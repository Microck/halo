#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A library instance belongs to one tokenizer. The tables are immutable once
 * setup returns. All offsets in the Arrow string buffers are signed int32. */
typedef struct {
  int left, right, token;
} Merge;
static char *symbols;
static int *offsets, *words, *ranks;
static unsigned word_mask, rank_mask;
static Merge *merges;
static unsigned char adjacent[256][256], *special;
static int ascii[128], bytes[256], space_id, longest_special;

static unsigned capacity_mask(int count) {
  unsigned n = 2;
  while (n < 2u * count)
    n *= 2;
  return n - 1;
}
static unsigned hash_text(const unsigned char *p, int length) {
  unsigned h = 2166136261u;
  for (int i = 0; i < length; i++)
    h = (h ^ p[i]) * 16777619u;
  return h ^ (h >> 16);
}
static unsigned hash_pair(unsigned a, unsigned b) {
  unsigned h = a * 0x9e3779b1u + b * 0x85ebca77u;
  h ^= h >> 16;
  h *= 0x7feb352du;
  return h ^ (h >> 15);
}
static int lookup(const unsigned char *s, int n) {
  unsigned slot = hash_text(s, n) & word_mask;
  while (words[slot]) {
    int id = words[slot] - 1;
    if (offsets[id + 1] - offsets[id] == n &&
        !memcmp(s, symbols + offsets[id], n))
      return id;
    slot = (slot + 1) & word_mask;
  }
  return -1;
}
static int rank_of(int a, int b) {
  unsigned slot = hash_pair(a, b) & rank_mask;
  while (ranks[slot]) {
    int rank = ranks[slot] - 1;
    if (merges[rank].left == a && merges[rank].right == b)
      return rank;
    slot = (slot + 1) & rank_mask;
  }
  return INT_MAX;
}
void release_tables(void) {
  free(symbols);
  free(offsets);
  free(words);
  free(ranks);
  free(merges);
  free(special);
}
static int marker(const unsigned char *p, int n) {
  return n >= 3 && p[0] == 0xe2 && p[1] == 0x96 && p[2] == 0x81;
}
int setup(const unsigned char *vocab, const int *ends, int nv,
          const unsigned char *parts, const int *boundaries, int nm,
          const int *special_ids, int ns) {
  if (nv <= 0 || nv > 0x1000000 || nm <= 0 || nm > 0x1000000)
    return -1;
  word_mask = capacity_mask(nv);
  rank_mask = capacity_mask(nm);
  words = calloc(word_mask + 1, sizeof(int));
  ranks = calloc(rank_mask + 1, sizeof(int));
  offsets = malloc((size_t)(nv + 1) * sizeof(int));
  symbols = malloc(ends[nv]);
  merges = malloc((size_t)nm * sizeof(Merge));
  special = calloc(nv, 1);
  if (!words || !ranks || !offsets || !symbols || !merges || !special)
    return -1;
  memcpy(offsets, ends, (size_t)(nv + 1) * sizeof(int));
  memcpy(symbols, vocab, ends[nv]);
  for (int id = 0; id < nv; id++) {
    unsigned slot =
        hash_text(vocab + ends[id], ends[id + 1] - ends[id]) & word_mask;
    while (words[slot])
      slot = (slot + 1) & word_mask;
    words[slot] = id + 1;
  }
  for (int i = 0; i < ns; i++) {
    int id = special_ids[i];
    if (id < 0 || id >= nv)
      return -1;
    special[id] = 1;
    if (longest_special < ends[id + 1] - ends[id])
      longest_special = ends[id + 1] - ends[id];
  }
  space_id = lookup((const unsigned char *)"▁", 3);
  if (space_id < 0)
    return -1;
  for (int i = 0; i < 128; i++) {
    unsigned char c = i;
    ascii[i] = i == ' ' ? space_id : lookup(&c, 1);
  }
  for (int i = 0; i < 256; i++) {
    char label[7];
    snprintf(label, sizeof(label), "<0x%02X>", i);
    bytes[i] = lookup((const unsigned char *)label, 6);
    if (bytes[i] < 0)
      return -1;
  }
  for (int i = 0; i < nm; i++) {
    int p = 2 * i, a = boundaries[p + 1] - boundaries[p],
        b = boundaries[p + 2] - boundaries[p + 1];
    const unsigned char *text = parts + boundaries[p];
    int left = lookup(text, a), right = lookup(text + a, b),
        token = lookup(text, a + b);
    if (left < 0 || right < 0 || token < 0 || !a || !b)
      return -1;
    /* Boundaries are safe when no merge result can cover the adjacent
     * bytes. Check all internal boundaries, including alternate merges. */
    int previous = -1;
    for (int j = 0; j < a + b;) {
      int c = text[j++];
      if (marker(text + j - 1, a + b - j + 1)) {
        c = ' ';
        j += 2;
      }
      if (previous >= 0)
        adjacent[previous][c] = 1;
      previous = c;
    }
    merges[i] = (Merge){left, right, token};
    unsigned slot = hash_pair(left, right) & rank_mask;
    while (ranks[slot])
      slot = (slot + 1) & rank_mask;
    ranks[slot] = i + 1;
  }
  /* Byte-fallback labels represent individual input bytes, so their textual
   * spelling cannot prove an input boundary. Decline such merge layouts. */
  for (int i = 0; i < nm; i++) {
    int l = merges[i].left, r = merges[i].right;
    if ((ends[l + 1] - ends[l] == 6 && !memcmp(vocab + ends[l], "<0x", 3)) ||
        (ends[r + 1] - ends[r] == 6 && !memcmp(vocab + ends[r], "<0x", 3)))
      return -1;
  }
  return 0;
}

typedef struct {
  uint8_t length, count, bytes[30];
  int ids[12];
} Cached;
static _Thread_local Cached cache[16384];

/* Merge the lowest-ranked pair, breaking equal ranks by leftmost position.
 * A hit in the vocabulary alone does not establish its BPE encoding. */
static int emit(const unsigned char *s, int n, int *out) {
  if (!n)
    return 0;
  Cached *entry = &cache[hash_text(s, n) & 16383];
  if (n <= 30 && entry->length == n && !memcmp(entry->bytes, s, n)) {
    memcpy(out, entry->ids, entry->count * sizeof(int));
    return entry->count;
  }
  if (n > 1024)
    return -1;
  int count = 0;
  for (int i = 0; i < n;) {
    unsigned char c = s[i];
    int k = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
    if (i + k > n)
      return -1;
    int id = k == 1 ? ascii[c] : lookup(s + i, k);
    if (id >= 0)
      out[count++] = id;
    else
      for (int j = 0; j < k; j++)
        out[count++] = bytes[s[i + j]];
    i += k;
  }
  int rank[1024];
  for (int i = 1; i < count; i++)
    rank[i - 1] = rank_of(out[i - 1], out[i]);
  while (count > 1) {
    int best = INT_MAX, index = -1;
    for (int i = 0; i < count - 1; i++)
      if (rank[i] < best) {
        best = rank[i];
        index = i;
      }
    if (index < 0)
      break;
    out[index] = merges[best].token;
    memmove(out + index + 1, out + index + 2,
            (count - index - 2) * sizeof(int));
    count--;
    if (index + 1 < count) {
      memmove(rank + index + 1, rank + index + 2,
              (count - index - 2) * sizeof(int));
      rank[index] = rank_of(out[index], out[index + 1]);
    }
    if (index)
      rank[index - 1] = rank_of(out[index - 1], out[index]);
  }
  if (n <= 30 && count <= 12) {
    entry->length = n;
    entry->count = count;
    memcpy(entry->bytes, s, n);
    memcpy(entry->ids, out, count * sizeof(int));
  }
  return count;
}
static int encode(const unsigned char *s, int n, int *out) {
  int used = 0, start = 0;
  for (int i = 0; i < n; i++) {
    int special_end = i, id = -1;
    if (s[i] == '<') {
      for (int j = i + 1; j < n && j - i < longest_special; j++)
        if (s[j] == '>') {
          int v = lookup(s + i, j - i + 1);
          if (v >= 0 && special[v]) {
            id = v;
            special_end = j + 1;
          }
        }
    }
    if (id >= 0 ||
        (i > start && (s[i] & 0xc0) != 0x80 && !adjacent[s[i - 1]][s[i]])) {
      int count = emit(s + start, i - start, out + used);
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
  int count = emit(s + start, n - start, out + used);
  return count < 0 ? -1 : used + count;
}
int encode_rows(const unsigned char *text, const int *starts, int rows,
                int *cursor, int *boundaries, int *out, int eos) {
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
      int count = encode(row, n, out + used);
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
