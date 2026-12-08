#include "gemma-tables.h"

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
