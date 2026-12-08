#include <stdint.h>
#include <string.h>

// A flat, non-null PLAIN BYTE_ARRAY page consists of one little-endian length
// and its bytes per row. Move payloads forward in their own decompression
// buffer and return standard Arrow string offsets.
int compact(unsigned char *bytes, int size, int start, int count,
            int32_t *offsets) {
  if (!bytes || !offsets || size < 0 || count < 0 || start < 0 || start > size)
    return -1;
  int source = start, output = 0;
  offsets[0] = 0;
  for (int row = 0; row < count; ++row) {
    if (size - source < 4)
      return -1;
    uint32_t length;
    memcpy(&length, bytes + source, 4);
    source += 4;
    if (length > (uint32_t)(size - source))
      return -1;
    memmove(bytes + output, bytes + source, length);
    source += (int)length;
    output += (int)length;
    offsets[row + 1] = output;
  }
  return source == size ? output : -1;
}
