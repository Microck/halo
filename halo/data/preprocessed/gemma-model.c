#include "gemma-tables.h"
#include <stdio.h>
#include <stdlib.h>

/* Each loaded model library owns its storage until the Python tokenizer is
 * released. */
static GemmaModel storage;
const GemmaModel *model_address(void) { return &storage; }
static unsigned capacity_mask(int count) {
  unsigned n = 2;
  while (n < 2u * count)
    n *= 2;
  return n - 1;
}
void release_tables(void) {
  free(storage.symbols);
  free(storage.offsets);
  free(storage.words);
  free(storage.ranks);
  free(storage.merges);
  free(storage.special);
  free(storage.verified);
}
/* Unpack the two large model tables directly to string buffers. Metadata stays
 * with the JSON library. Other serializers (including escaped surrogate pairs)
 * use the ordinary HF loader. All positions are relative to the source file. */
typedef struct {
  const unsigned char *src;
  int pos, size;
  unsigned char *raw;
  int used, *ends, count;
} Reader;
static int take_char(Reader *r, int c) {
  while (r->pos < r->size && (r->src[r->pos] == ' ' || r->src[r->pos] == '\t' ||
                              r->src[r->pos] == '\r' || r->src[r->pos] == '\n'))
    r->pos++;
  if (r->pos == r->size || r->src[r->pos] != c)
    return 0;
  r->pos++;
  return 1;
}
static int read_string(Reader *r) {
  if (!take_char(r, '"'))
    return 0;
  while (r->pos < r->size) {
    unsigned c = r->src[r->pos++];
    if (c == '"') {
      r->ends[++r->count] = r->used;
      return 1;
    }
    if (c < 32)
      return 0;
    if (c == '\\') {
      if (r->pos == r->size)
        return 0;
      c = r->src[r->pos++];
      switch (c) {
      case '"':
      case '/':
      case '\\':
        break;
      case 'n':
        c = '\n';
        break;
      case 'r':
        c = '\r';
        break;
      case 't':
        c = '\t';
        break;
      case 'f':
        c = '\f';
        break;
      case 'b':
        c = '\b';
        break;
      case 'u': {
        if (r->size - r->pos < 4)
          return 0;
        unsigned cp = 0;
        for (int i = 0; i < 4; i++) {
          unsigned h = r->src[r->pos++];
          if (h >= '0' && h <= '9')
            h -= '0';
          else if ((h | 32) >= 'a' && (h | 32) <= 'f')
            h = (h | 32) - 'a' + 10;
          else
            return 0;
          cp = cp * 16 + h;
        }
        if (cp >= 0xd800 && cp <= 0xdfff)
          return 0;
        if (cp >= 0x800) {
          r->raw[r->used++] = 0xe0 | (cp >> 12);
          r->raw[r->used++] = 0x80 | ((cp >> 6) & 63);
        } else if (cp >= 128)
          r->raw[r->used++] = 0xc0 | (cp >> 6);
        c = cp < 128 ? cp : 0x80 | (cp & 63);
        break;
      }
      default:
        return 0;
      }
    }
    r->raw[r->used++] = c;
  }
  return 0;
}
int unpack(const unsigned char *src, int size, int pairs, unsigned char *raw,
           int *ends, int *consumed) {
  Reader r = {src, 0, size, raw, 0, ends, 0};
  ends[0] = 0;
  if (!take_char(&r, pairs ? '[' : '{'))
    return -1;
  do {
    if (pairs) {
      if (!take_char(&r, '[') || !read_string(&r) || !take_char(&r, ',') ||
          !read_string(&r) || !take_char(&r, ']'))
        return -1;
    } else {
      if (!read_string(&r) || !take_char(&r, ':'))
        return -1;
      while (r.pos < r.size && (src[r.pos] == ' ' || src[r.pos] == '\n' ||
                                src[r.pos] == '\r' || src[r.pos] == '\t'))
        r.pos++;
      if (r.pos == r.size || src[r.pos] < '0' || src[r.pos] > '9')
        return -1;
      int id = 0;
      do {
        if (id > 0x1000000)
          return -1;
        id = id * 10 + src[r.pos++] - '0';
      } while (r.pos < r.size && src[r.pos] >= '0' && src[r.pos] <= '9');
      if (id != r.count - 1)
        return -1;
    }
  } while (take_char(&r, ','));
  if (!take_char(&r, pairs ? ']' : '}'))
    return -1;
  /* The normalizer maps both a literal marker and U+0020 to U+2581.
   * Store that class as one byte so a raw document span can query the
   * vocabulary directly. An actual space in a model symbol is ambiguous. */
  int start = 0, write = 0;
  for (int id = 0; id < r.count; id++) {
    int stop = ends[id + 1];
    for (int i = start; i < stop;) {
      if (raw[i] == ' ')
        return -1;
      if (marker(raw + i, stop - i)) {
        raw[write++] = ' ';
        i += 3;
      } else
        raw[write++] = raw[i++];
    }
    start = stop;
    ends[id + 1] = write;
  }
  *consumed = r.pos;
  return r.count;
}

int token_id(const unsigned char *text, int len) {
  return lookup(&storage, text, len);
}
int setup(const unsigned char *vocab, const int *ends, int nv,
          const unsigned char *parts, const int *boundaries, int nm,
          const int *special_ids, int ns) {
  if (nv <= 0 || nv > 0x1000000 || nm <= 0 || nm > 0x1000000)
    return -1;
  storage.word_mask = capacity_mask(nv);
  storage.rank_mask = capacity_mask(nm);
  storage.words = calloc(storage.word_mask + 1, sizeof(int));
  storage.ranks = calloc(storage.rank_mask + 1, sizeof(int));
  storage.offsets = malloc((size_t)(nv + 1) * sizeof(int));
  storage.symbols = malloc(ends[nv]);
  storage.merges = malloc((size_t)nm * sizeof(Merge));
  storage.special = calloc(nv, 1);
  storage.verified = calloc(nv, sizeof(*storage.verified));
  if (!storage.words || !storage.ranks || !storage.offsets ||
      !storage.symbols || !storage.merges || !storage.special ||
      !storage.verified)
    return -1;
  memcpy(storage.offsets, ends, (size_t)(nv + 1) * sizeof(int));
  memcpy(storage.symbols, vocab, ends[nv]);
  for (int id = 0; id < nv; id++) {
    unsigned slot = hash_text(vocab + ends[id], ends[id + 1] - ends[id]) &
                    storage.word_mask;
    while (storage.words[slot])
      slot = (slot + 1) & storage.word_mask;
    storage.words[slot] = id + 1;
  }
  for (int i = 0; i < ns; i++) {
    int id = special_ids[i];
    if (id < 0 || id >= nv)
      return -1;
    storage.special[id] = 1;
    if (storage.longest_special < ends[id + 1] - ends[id])
      storage.longest_special = ends[id + 1] - ends[id];
  }
  int space_id = lookup(&storage, (const unsigned char *)" ", 1);
  if (space_id < 0)
    return -1;
  for (int i = 0; i < 128; i++) {
    unsigned char c = i;
    storage.ascii[i] = i == ' ' ? space_id : lookup(&storage, &c, 1);
  }
  for (int i = 0; i < 256; i++) {
    char label[7];
    snprintf(label, sizeof(label), "<0x%02X>", i);
    storage.bytes[i] = lookup(&storage, (const unsigned char *)label, 6);
    if (storage.bytes[i] < 0)
      return -1;
  }
  for (int i = 0; i < nm; i++) {
    int p = 2 * i, a = boundaries[p + 1] - boundaries[p],
        b = boundaries[p + 2] - boundaries[p + 1];
    const unsigned char *text = parts + boundaries[p];
    int left = lookup(&storage, text, a), right = lookup(&storage, text + a, b),
        token = lookup(&storage, text, a + b);
    if (left < 0 || right < 0 || token < 0 || !a || !b)
      return -1;
    /* Boundaries are safe when no merge result can cover the adjacent
     * bytes. Check all internal boundaries, including alternate
     * merges. */
    int previous = -1;
    for (int j = 0; j < a + b;) {
      int c = text[j++];
      if (marker(text + j - 1, a + b - j + 1)) {
        c = ' ';
        j += 2;
      }
      if (previous >= 0)
        storage.adjacent[previous][c] = 1;
      previous = c;
    }
    storage.merges[i] = (Merge){left, right, token};
    unsigned slot = hash_pair(left, right) & storage.rank_mask;
    while (storage.ranks[slot])
      slot = (slot + 1) & storage.rank_mask;
    storage.ranks[slot] = i + 1;
  }
  /* Byte-fallback labels represent individual input bytes, so their
   * textual spelling cannot prove an input boundary. Decline such merge
   * layouts. */
  for (int i = 0; i < nm; i++) {
    int l = storage.merges[i].left, r = storage.merges[i].right;
    if ((ends[l + 1] - ends[l] == 6 && !memcmp(vocab + ends[l], "<0x", 3)) ||
        (ends[r + 1] - ends[r] == 6 && !memcmp(vocab + ends[r], "<0x", 3)))
      return -1;
  }
  for (int a = 0; a < 128; a++)
    if (storage.ascii[a] < 0)
      storage.ascii[a] = storage.bytes[a];
  for (int a = 0; a < 128; a++)
    for (int b = 0; b < 128; b++)
      storage.ascii_pair[a][b] =
          rank_of(&storage, storage.ascii[a], storage.ascii[b]);
  return 0;
}
