/* Decode ordered vocabulary maps and BPE pairs into packed UTF-8 buffers.
 * The caller validates the surrounding tokenizer metadata with its JSON parser. */
#include <limits.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  unsigned char *text;
  int32_t *offsets;
  int count, capacity, bytes, end;
} Strings;

static void whitespace(const unsigned char **p, const unsigned char *end) {
  while (*p < end && (**p == ' ' || **p == '\n' || **p == '\t' || **p == '\r')) ++*p;
}
static int take(const unsigned char **p, const unsigned char *end, unsigned char c) {
  whitespace(p, end);
  if (*p == end || **p != c) return 0;
  ++*p;
  return 1;
}
static int hex4(const unsigned char **p, const unsigned char *end) {
  if (end - *p < 4) return -1;
  int code = 0;
  for (int i = 0; i < 4; ++i) {
    unsigned c = *(*p)++;
    int digit = c >= '0' && c <= '9' ? (int)c - '0' :
                c >= 'a' && c <= 'f' ? (int)c - 'a' + 10 :
                c >= 'A' && c <= 'F' ? (int)c - 'A' + 10 : -1;
    if (digit < 0) return -1;
    code = (code << 4) | digit;
  }
  return code;
}
static void append_codepoint(Strings *s, unsigned cp) {
  if (cp < 0x80) {
    s->text[s->bytes++] = (unsigned char)cp;
  } else {
    if (cp < 0x800) {
      s->text[s->bytes++] = (unsigned char)(0xc0 | (cp >> 6));
    } else {
      if (cp < 0x10000) {
        s->text[s->bytes++] = (unsigned char)(0xe0 | (cp >> 12));
      } else {
        s->text[s->bytes++] = (unsigned char)(0xf0 | (cp >> 18));
        s->text[s->bytes++] = (unsigned char)(0x80 | ((cp >> 12) & 63));
      }
      s->text[s->bytes++] = (unsigned char)(0x80 | ((cp >> 6) & 63));
    }
    s->text[s->bytes++] = (unsigned char)(0x80 | (cp & 63));
  }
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
  while (*p < end) {
    unsigned c = *(*p)++;
    if (c == '"') {
      s->offsets[++s->count] = s->bytes;
      return 1;
    }
    if (c == '\\') {
      if (*p == end) return 0;
      c = *(*p)++;
      switch (c) {
        case '"': case '\\': case '/': break;
        case 'b': c = '\b'; break;
        case 'f': c = '\f'; break;
        case 'n': c = '\n'; break;
        case 'r': c = '\r'; break;
        case 't': c = '\t'; break;
        case 'u': {
          int cp = hex4(p, end);
          if (cp < 0 || (cp >= 0xdc00 && cp <= 0xdfff)) return 0;
          if (cp >= 0xd800 && cp <= 0xdbff) {
            if (end - *p < 6 || (*p)[0] != '\\' || (*p)[1] != 'u') return 0;
            *p += 2;
            int low = hex4(p, end);
            if (low < 0xdc00 || low > 0xdfff) return 0;
            cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
          }
          append_codepoint(s, (unsigned)cp);
          continue;
        }
        default: return 0;
      }
    } else if (c < 32) {
      return 0;
    } else if (c >= 128) {
      if (c < 0xc2 || c > 0xf4) return 0;
      int more = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
      if (end - *p < more) return 0;
      unsigned cp = c & (0x7f >> (more + 1));
      unsigned minimum = more == 1 ? 0x80 : more == 2 ? 0x800 : 0x10000;
      for (int i = 0; i < more; ++i) {
        unsigned b = (*p)[i];
        if ((b & 0xc0) != 0x80) return 0;
        cp = (cp << 6) | (b & 63);
      }
      if (cp < minimum || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) return 0;
      s->text[s->bytes++] = (unsigned char)c;
      memcpy(s->text + s->bytes, *p, (size_t)more);
      s->bytes += more;
      *p += more;
      continue;
    }
    s->text[s->bytes++] = (unsigned char)c;
  }
  return 0;
}
static int id(const unsigned char **p, const unsigned char *end, int expected) {
  whitespace(p, end);
  if (*p == end || **p < '0' || **p > '9') return 0;
  const unsigned char *start = *p;
  int value = 0;
  do {
    unsigned digit = *(*p)++ - '0';
    if (value > (INT_MAX - (int)digit) / 10) return 0;
    value = 10 * value + (int)digit;
  } while (*p < end && **p >= '0' && **p <= '9');
  return value == expected && (*start != '0' || *p == start + 1);
}
int read_strings(const unsigned char *raw, int size, int start, int merges, Strings *s) {
  if (!raw || !s || size < 1 || start < 0 || start >= size ||
      (merges != 0 && merges != 1) || s->text || s->offsets ||
      s->count || s->capacity || s->bytes || s->end) return 0;
  const unsigned char *p = raw + start, *end = raw + size;
  s->capacity = 1024;
  s->offsets = malloc((size_t)s->capacity * sizeof(*s->offsets));
  s->text = malloc((size_t)(size - start));
  if (!s->offsets || !s->text || !take(&p, end, merges ? '[' : '{')) return 0;
  s->offsets[0] = 0;
  if (!take(&p, end, merges ? ']' : '}')) {
    do {
      if (merges && !take(&p, end, '[')) return 0;
      if (!string(&p, end, s) || !take(&p, end, merges ? ',' : ':')) return 0;
      if (merges) {
        if (!string(&p, end, s) || !take(&p, end, ']')) return 0;
      } else if (!id(&p, end, s->count - 1)) return 0;
    } while (take(&p, end, ','));
    if (!take(&p, end, merges ? ']' : '}')) return 0;
  }
  s->end = (int)(p - raw);
  return 1;
}
int find_string(const Strings *s, const unsigned char *text, int size) {
  if (!s || !s->offsets || !s->text || !text || size < 0) return -1;
  for (int i = 0; i < s->count; ++i)
    if (s->offsets[i + 1] - s->offsets[i] == size &&
        !memcmp(s->text + s->offsets[i], text, (size_t)size)) return i;
  return -1;
}
void release_strings(Strings *s) {
  if (!s) return;
  free(s->offsets);
  free(s->text);
  memset(s, 0, sizeof(*s));
}
