#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Native read of one flat PLAIN BYTE_ARRAY column chunk, called without the GIL.
 * chunk_pages lists its v1 data pages from the Thrift Compact page headers, and
 * decode_pages decompresses and compacts them on an OpenMP team. Every check
 * mirrors the Python reader it replaced; any surprise returns -1 and the caller
 * reads the file with the ordinary Parquet reader instead. */

/* Thrift Compact unsigned varint of at most ten bytes that fits 64 bits. */
static int varint(const unsigned char *raw, int64_t size, int64_t *at, uint64_t *out) {
  uint64_t value = 0;
  for (int shift = 0; shift < 70; shift += 7) {
    if (*at >= size)
      return -1;
    unsigned b = raw[(*at)++];
    if (shift == 63 && (b & 127) > 1)
      return -1;
    value |= (uint64_t)(b & 127) << shift;
    if (b < 128) {
      *out = value;
      return 0;
    }
  }
  return -1;
}
static int zigzag(const unsigned char *raw, int64_t size, int64_t *at, int64_t *out) {
  uint64_t n;
  if (varint(raw, size, at, &n))
    return -1;
  *out = (int64_t)(n >> 1) ^ -(int64_t)(n & 1);
  return 0;
}

/* Integer fields 1-7 of a struct; bit k of `have` marks field k as an integer.
 * A later duplicate field replaces an earlier one, as a dict would. */
typedef struct {
  int64_t value[8];
  unsigned have;
} Fields;

/* Parse one struct. `into` keeps its integer fields and `nested`, when given,
 * receives the integer fields of struct field 5 (the data page header). */
static int parse_struct(const unsigned char *raw, int64_t size, int64_t *at, int level, Fields *into, Fields *nested) {
  if (level > 12)
    return -1;
  int64_t prev = 0;
  for (;;) {
    if (*at >= size)
      return -1;
    unsigned tag = raw[(*at)++];
    if (!tag)
      return 0;
    unsigned type = tag & 15, delta = tag >> 4;
    if (delta)
      prev += delta;
    else if (zigzag(raw, size, at, &prev))
      return -1;
    int known = into && prev >= 1 && prev <= 7;
    if (known)
      into->have &= ~(1u << prev);
    if (type == 4 || type == 5 || type == 6) {
      int64_t v;
      if (zigzag(raw, size, at, &v))
        return -1;
      if (known) {
        into->value[prev] = v;
        into->have |= 1u << prev;
      }
    } else if (type == 12) {
      Fields *inner = known && prev == 5 ? nested : NULL;
      if (inner)
        inner->have = 0;
      if (parse_struct(raw, size, at, level + 1, inner, NULL))
        return -1;
      if (known && prev == 5 && nested)
        into->have |= 1u << 5;
    } else if (type == 8) {
      uint64_t length;
      if (varint(raw, size, at, &length) || length > (uint64_t)(size - *at))
        return -1;
      *at += (int64_t)length;
    } else if (type == 1 || type == 2) {
      /* Booleans live in the type nibble. Never an integer field. */
    } else if (type == 3) {
      if (*at >= size)
        return -1;
      ++*at;
    } else {
      return -1;
    }
  }
}

/* List the trailing run of PLAIN v1 data pages of the column chunk at
 * [start, start + length) in a file of `size` bytes. Earlier pages that follow
 * a dictionary-encoded page count toward *prefix and are left to the caller.
 * When `pages` is non-null it receives (header_end, size, unpacked, values) per
 * page. Pass the prefix from the count pass so only the trailing run writes
 * descriptors, even when an earlier PLAIN run was longer. Returns the page count, or -1. */
int64_t chunk_pages(const unsigned char *raw, int64_t size, int64_t start, int64_t length, int64_t num_values,
                    int64_t *pages, int64_t *prefix) {
  if (start < 0 || start > size || length < 0 || length > size - start || num_values < 0)
    return -1;
  int64_t at = start, end = start + length, count = 0, values = 0;
  int64_t skip = pages ? *prefix : 0;
  *prefix = 0;
  while (at < end) {
    Fields header = {0}, data = {0};
    if (parse_struct(raw, size, &at, 0, &header, &data))
      return -1;
    if ((header.have & 0xe) != 0xe)
      return -1;
    int64_t type = header.value[1], unpacked = header.value[2], bytes = header.value[3], header_end = at;
    if (bytes > end - header_end)
      return -1;
    at = header_end + bytes;
    if (bytes <= 0 || unpacked <= 0)
      return -1;
    if (type == 2)
      continue;
    if (type != 0 || !(header.have & (1u << 5)) || (data.have & 6) != 6)
      return -1;
    int64_t n = data.value[1];
    if (n <= 0 || n > num_values - *prefix - values || unpacked > 64 * 1024 * 1024)
      return -1;
    if (data.value[2] != 0) {
      *prefix += values + n;
      values = count = 0;
      continue;
    }
    if (pages && *prefix == skip) {
      pages[4 * count] = header_end;
      pages[4 * count + 1] = bytes;
      pages[4 * count + 2] = unpacked;
      pages[4 * count + 3] = n;
    }
    ++count;
    values += n;
  }
  return *prefix + values == num_values ? count : -1;
}

/* Raw Snappy block decoder. Decodes src[0, size) into dst, whose capacity is
 * cap bytes; the stream's preamble must declare exactly cap bytes. Returns 0 on
 * success and -1 on any malformed or out-of-bounds input.
 *
 * Fast paths copy 16 bytes at a time and so may write up to 15 bytes past
 * an element's end; they run only while that stays inside dst, and the tail
 * uses exact byte copies. Reads past an element stay inside src the same way. */
static inline uint32_t load32(const unsigned char *p) {
  uint32_t v;
  memcpy(&v, p, 4);
  return v;
}
static inline void copy16(unsigned char *d, const unsigned char *s) { memcpy(d, s, 16); }
typedef struct {
  const unsigned char *ip, *end;
  unsigned char *dst, *op, *limit;
} Stream;

static int begin_stream(Stream *stream, const unsigned char *src, size_t size, unsigned char *dst, size_t cap) {
  const unsigned char *ip = src, *iend = src + size;
  uint64_t declared = 0;
  for (int shift = 0;; shift += 7) {
    if (ip == iend || shift > 35)
      return -1;
    unsigned b = *ip++;
    declared |= (uint64_t)(b & 127) << shift;
    if (b < 128)
      break;
  }
  if (declared != cap)
    return -1;
  *stream = (Stream){ip, iend, dst, dst, dst + cap};
  return 0;
}

static int decode_element(Stream *stream) {
  const unsigned char *ip = stream->ip, *iend = stream->end;
  unsigned char *op = stream->op, *dst = stream->dst, *oend = stream->limit;
  unsigned tag = *ip++;
  if ((tag & 3) == 0) {
    size_t len = (tag >> 2) + 1;
    if (len > 60) {
      unsigned extra = (unsigned)len - 60;
      if ((size_t)(iend - ip) < extra)
        return -1;
      len = 0;
      for (unsigned k = 0; k < extra; ++k)
        len |= (size_t)ip[k] << (8 * k);
      len += 1;
      ip += extra;
    }
    if ((size_t)(iend - ip) < len || (size_t)(oend - op) < len)
      return -1;
    memcpy(op, ip, len);
    stream->op = op + len;
    stream->ip = ip + len;
    return 0;
  }
  size_t len, offset;
  if ((tag & 3) == 1) {
    if (ip == iend)
      return -1;
    len = ((tag >> 2) & 7) + 4;
    offset = ((size_t)(tag >> 5) << 8) | *ip++;
  } else if ((tag & 3) == 2) {
    if (iend - ip < 2)
      return -1;
    len = (tag >> 2) + 1;
    offset = (size_t)ip[0] | ((size_t)ip[1] << 8);
    ip += 2;
  } else {
    if (iend - ip < 4)
      return -1;
    len = (tag >> 2) + 1;
    offset = load32(ip);
    ip += 4;
  }
  if (offset == 0 || offset > (size_t)(op - dst) || (size_t)(oend - op) < len)
    return -1;
  const unsigned char *from = op - offset;
  /* A copy can extend the very pattern it reads. */
  for (size_t k = 0; k < len; ++k)
    op[k] = from[k];
  stream->ip = ip;
  stream->op = op + len;
  return 0;
}

/* The common tags describe a literal or a non-overlapping copy of at
 * most 16 bytes. Advance both page cursors independently, so each load
 * of the next tag can proceed while the other page copies its bytes. */
typedef struct {
  uint16_t mask, high;
  unsigned char input, output;
  uint16_t minimum;
} Tag;
/* A step reads up to 17 bytes and writes 16. The caller budgets
 * four steps at a time. Return without consuming a tag that needs
 * overlap handling, an extended length or a checked offset. */
static inline int step(const unsigned char **src, unsigned char **dst, const unsigned char *start, const Tag *tags) {
  const unsigned char *ip = *src;
  unsigned char *op = *dst;
  Tag tag = tags[*ip];
  size_t offset = (load32(ip + 1) & tag.mask) | tag.high;
  if (__builtin_expect(offset < tag.minimum || offset > (size_t)(op - start), 0))
    return 0;
  copy16(op, offset ? op - offset : ip + 1);
  *src = ip + tag.input;
  *dst = op + tag.output;
  return 1;
}

static int decode_pair(Stream *a, Stream *b, const Tag *tags) {
  const unsigned char *left = a->ip, *right = b->ip;
  unsigned char *x = a->op, *y = b->op;
  while (a->end - left >= 68 && b->end - right >= 68 && a->limit - x >= 64 && b->limit - y >= 64) {
    #pragma GCC unroll 4
    for (int i = 0; i < 4; ++i) {
      if (!step(&left, &x, a->dst, tags)) {
        a->ip = left;
        a->op = x;
        if (decode_element(a)) return -1;
        left = a->ip;
        x = a->op;
        break;
      }
      if (!step(&right, &y, b->dst, tags)) {
        b->ip = right;
        b->op = y;
        if (decode_element(b)) return -1;
        right = b->ip;
        y = b->op;
        break;
      }
    }
  }
  a->ip = left;
  a->op = x;
  b->ip = right;
  b->op = y;
  return 0;
}

static int finish_stream(Stream *s, const Tag *tags) {
  while (s->ip < s->end) {
    if (s->end - s->ip >= 17 && s->limit - s->op >= 16 && step(&s->ip, &s->op, s->dst, tags))
      continue;
    if (decode_element(s)) return -1;
  }
  return s->op == s->limit ? 0 : -1;
}

/* Skip the definition levels of a nullable page after checking that every value
 * is present: a 4-byte length, then RLE or bit-packed runs of ones covering
 * exactly `count` values. Returns the offset of the first value, or -1. */
static int64_t skip_levels(const unsigned char *bytes, int64_t size, int64_t count) {
  if (size < 4)
    return -1;
  uint32_t levels;
  memcpy(&levels, bytes, 4);
  int64_t at = 4, total = 0;
  while (total < count) {
    uint64_t h;
    if (varint(bytes, size, &at, &h))
      return -1;
    uint64_t num = h >> 1;
    if (!num)
      return -1;
    if (h & 1) {
      for (uint64_t k = 0; k < num; ++k) {
        if (at >= size)
          return -1;
        unsigned bits = bytes[at++];
        int64_t used = count - total < 8 ? count - total : 8;
        if (used <= 0 || (bits & ((1u << used) - 1)) != (1u << used) - 1)
          return -1;
        total += used;
      }
    } else {
      if (at >= size || bytes[at++] != 1)
        return -1;
      if (num > (uint64_t)(count - total))
        return -1;
      total += (int64_t)num;
    }
  }
  return total == count && at == 4 + (int64_t)levels ? at : -1;
}

/* A PLAIN BYTE_ARRAY page is one little-endian length and its bytes per row.
 * Move payloads forward in place and write standard Arrow string offsets.
 * Returns the payload length, or -1. */
static int64_t compact(unsigned char *bytes, int64_t size, int64_t start, int64_t count, int32_t *offsets) {
  int64_t source = start, output = 0;
  offsets[0] = 0;
  for (int64_t row = 0; row < count; ++row) {
    if (size - source < 4)
      return -1;
    uint32_t length;
    memcpy(&length, bytes + source, 4);
    source += 4;
    if (length > (uint64_t)(size - source))
      return -1;
    memmove(bytes + output, bytes + source, length);
    source += length;
    output += length;
    offsets[row + 1] = (int32_t)output;
  }
  return source == size ? output : -1;
}

/* Decode the pages from chunk_pages. Page k decompresses into out + out_at[k]
 * (unpacked bytes), writes values + 1 offsets at offsets + offsets_at[k] and
 * its payload length to used[k]. The team takes the largest pages first so
 * the last page to finish is a small one. Returns 0, or -1 if any page fails. */
int decode_pages(const unsigned char *raw, const int64_t *pages, int count, int nullable, unsigned char *out,
                 const int64_t *out_at, int32_t *offsets, const int64_t *offsets_at, int64_t *used, int threads) {
  int *order = malloc(sizeof(int) * (count ? count : 1));
  if (!order)
    return -1;
  for (int i = 0; i < count; ++i) {
    int j = i;
    for (; j > 0 && pages[4 * order[j - 1] + 2] < pages[4 * i + 2]; --j)
      order[j] = order[j - 1];
    order[j] = i;
  }
  /* Tags outside the fast path use a zero offset and require at least one, so
   * step sends them to decode_element without advancing either pointer.
   * Literals select ip+1 with offset zero. Copies require 16 bytes of history. */
  Tag tags[256];
  for (int i = 0; i < 256; ++i)
    tags[i] = (Tag){.minimum = 1};
  for (int i = 0; i < 16; ++i) {
    tags[i * 4] = (Tag){0, 0, i + 2, i + 1, 0};
    tags[i * 4 + 2] = (Tag){65535, 0, 3, i + 1, 16};
  }
  for (int i = 0; i < 64; ++i)
    tags[i * 4 + 1] = (Tag){255, (i >> 3) << 8, 2, (i & 7) + 4, 16};
  int failed = 0;
  #pragma omp parallel for schedule(dynamic, 1) num_threads(threads) reduction(|:failed)
  for (int j = 0; j < count; j += 2) {
    Stream pageset[2];
    int lanes = count - j > 1 ? 2 : 1;
    int bad = 0;
    for (int i = 0; i < lanes; ++i) {
      int k = order[j + i];
      const int64_t *page = pages + 4 * k;
      bad |= begin_stream(&pageset[i], raw + page[0], page[1], out + out_at[k], page[2]);
    }
    if (!bad && lanes == 2)
      bad = decode_pair(&pageset[0], &pageset[1], tags);
    for (int i = 0; i < lanes; ++i) {
      int k = order[j + i];
      const int64_t *page = pages + 4 * k;
      unsigned char *bytes = out + out_at[k];
      int64_t result = -1;
      if (!bad && !finish_stream(&pageset[i], tags)) {
        int64_t first = nullable ? skip_levels(bytes, page[2], page[3]) : 0;
        if (first >= 0)
          result = compact(bytes, page[2], first, page[3], offsets + offsets_at[k]);
      }
      used[k] = result;
      failed |= result < 0;
    }
  }
  free(order);
  return failed ? -1 : 0;
}
