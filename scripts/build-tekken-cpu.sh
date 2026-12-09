#!/bin/sh
# Build the portable encoder (with its compiled Unicode classes), vocabulary reader and Parquet text page decoder.
set -eu
export LC_ALL=C SOURCE_DATE_EPOCH=0
test "$(gcc-11 -dumpfullversion)" = 11.4.0
ld.bfd --version | head -n 1 | grep -Fx 'GNU ld (GNU Binutils for Ubuntu) 2.38' >/dev/null
cd "$(dirname "$0")/../halo/data/preprocessed"
gcc-11 -std=c11 -O3 -march=x86-64 -mtune=generic -pthread -fopenmp -fPIC -shared -fno-ident -fuse-ld=bfd \
    -Wl,--build-id=none,-z,relro,-z,now -s \
    tekken-tables.c tekken-native.c parquet-text.c -o tekken-cpu-x86_64.so
sha256sum tekken-cpu-x86_64.so
