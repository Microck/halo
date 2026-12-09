#include "gemma-tables.h"
#include <stdio.h>
#include <stdlib.h>

/* Each model owns its tables, so one loaded library can serve several
 * tokenizers. The Python tokenizer releases its model when it is collected. */
static _Atomic unsigned long long generations;
static unsigned capacity_mask(int count) {
  unsigned n = 2;
  while (n < 2u * count)
    n *= 2;
  return n - 1;
}
/* Shared multi-token results: sized for every distinct piece of a large
 * corpus at a low load factor. Untouched slots are never paged in. */
#define MULTI_SLOTS (1u << 21)
void release_model(GemmaModel *model) {
  if (!model)
    return;
  free(model->symbols);
  free(model->offsets);
  free(model->pieces);
  free(model->pairs);
  free(model->merges);
  free(model->multi);
  free(model->special);
  free(model);
}
int model_token_id(const GemmaModel *model, const unsigned char *text, int len) {
  return lookup(model, text, len);
}
static int build(GemmaModel *model, const unsigned char *vocab, const int *ends, int nv,
                 const unsigned char *parts, const int *boundaries, int nm,
                 const int *special_ids, int ns, int workers);
GemmaModel *create_model(const unsigned char *vocab, const int *ends, int nv,
                         const unsigned char *parts, const int *boundaries, int nm,
                         const int *special_ids, int ns, int workers) {
  GemmaModel *model = calloc(1, sizeof(*model));
  if (!model)
    return NULL;
  model->generation = atomic_fetch_add(&generations, 1) + 1;
  if (build(model, vocab, ends, nv, parts, boundaries, nm, special_ids, ns, workers)) {
    release_model(model);
    return NULL;
  }
  return model;
}
static int build(GemmaModel *storage, const unsigned char *vocab, const int *ends, int nv,
                 const unsigned char *parts, const int *boundaries, int nm,
                 const int *special_ids, int ns, int workers) {
  if (nv <= 0 || nv > ID_LIMIT || nm <= 0 || nm > 0x1000000)
    return -1;
  storage->piece_mask = capacity_mask(nv);
  storage->pair_mask = capacity_mask(nm);
  storage->multi_mask = MULTI_SLOTS - 1;
  storage->pieces = calloc((size_t)storage->piece_mask + 1, sizeof(*storage->pieces));
  storage->pairs = calloc((size_t)storage->pair_mask + 1, sizeof(*storage->pairs));
  storage->multi = calloc(MULTI_SLOTS, sizeof(*storage->multi));
  storage->offsets = malloc((size_t)(nv + 1) * sizeof(int));
  storage->symbols = malloc(ends[nv] + 1);
  storage->merges = malloc((size_t)nm * sizeof(Merge));
  storage->special = calloc(nv, 1);
  if (!storage->pieces || !storage->pairs || !storage->multi || !storage->offsets ||
      !storage->symbols || !storage->merges || !storage->special)
    return -1;
  memcpy(storage->offsets, ends, (size_t)(nv + 1) * sizeof(int));
  memcpy(storage->symbols, vocab, ends[nv]);
  int bad = 0;
  /* Insert symbols concurrently. A slot goes empty (0) -> claimed (1) ->
   * published (2); a duplicate or empty symbol has no single ID for its
   * bytes, so the model is declined. */
#pragma omp parallel for num_threads(workers) reduction(| : bad) schedule(static)
  for (int id = 0; id < nv; id++) {
    const unsigned char *text = vocab + ends[id];
    int n = ends[id + 1] - ends[id];
    if (n <= 0 || n > UINT16_MAX) {
      bad = 1;
      continue;
    }
    uint64_t a, b;
    span_words(text, n, &a, &b);
    for (uint64_t slot = span_hash(a, b, n) & storage->piece_mask;;
         slot = (slot + 1) & storage->piece_mask) {
      PieceEntry *e = &storage->pieces[slot];
      uint8_t state = 0;
      if (__atomic_compare_exchange_n(&e->used, &state, 1, 0, __ATOMIC_ACQ_REL,
                                      __ATOMIC_ACQUIRE)) {
        e->first = a;
        e->last = b;
        e->id = id;
        e->length = n;
        __atomic_store_n(&e->used, 2, __ATOMIC_RELEASE);
        break;
      }
      while (state == 1)
        state = __atomic_load_n(&e->used, __ATOMIC_ACQUIRE);
      if (e->length == n && e->first == a && e->last == b &&
          (n <= 16 || !memcmp(text, vocab + ends[e->id], n))) {
        bad = 1;
        break;
      }
    }
  }
  if (bad)
    return -1;
  for (int i = 0; i < ns; i++) {
    int id = special_ids[i];
    if (id < 0 || id >= nv)
      return -1;
    storage->special[id] = 1;
    if (storage->longest_special < ends[id + 1] - ends[id])
      storage->longest_special = ends[id + 1] - ends[id];
  }
  int space_id = lookup(storage, (const unsigned char *)" ", 1);
  if (space_id < 0)
    return -1;
  for (int i = 0; i < 128; i++) {
    unsigned char c = i;
    storage->ascii[i] = i == ' ' ? space_id : lookup(storage, &c, 1);
  }
  for (int i = 0; i < 256; i++) {
    char label[7];
    snprintf(label, sizeof(label), "<0x%02X>", i);
    storage->bytes[i] = lookup(storage, (const unsigned char *)label, 6);
    if (storage->bytes[i] < 0)
      return -1;
  }
  for (int a = 0; a < 256; a++)
    for (int b = 0; b < 256; b++)
      storage->boundary[a][b] = (b & 0xc0) != 0x80;
#pragma omp parallel num_threads(workers) reduction(| : bad)
  {
#pragma omp for schedule(static)
  for (int i = 0; i < nm; i++) {
    int p = 2 * i, a = boundaries[p + 1] - boundaries[p],
        b = boundaries[p + 2] - boundaries[p + 1];
    const unsigned char *text = parts + boundaries[p];
    int left = lookup(storage, text, a), right = lookup(storage, text + a, b);
    int token = lookup(storage, text, a + b);
    /* Byte-fallback labels represent input bytes, not their printed names. */
    if (left < 0 || right < 0 || token < 0 || !a || !b ||
        (a == 6 && !memcmp(text, "<0x", 3)) ||
        (b == 6 && !memcmp(text + a, "<0x", 3)))
      bad = 1;
    storage->merges[i] = (Merge){left, right, token};
  }
  /* The implicit barrier above completes every merge before any insertion.
   * A repeated pair makes its rank ambiguous: decline the model. */
#pragma omp for schedule(static)
  for (int i = 0; i < nm; i++) {
    Merge m = storage->merges[i];
    if (m.left < 0 || m.right < 0)
      continue;
    uint64_t key = ((uint64_t)m.left << 20) | (unsigned)m.right;
    uint64_t value = ((uint64_t)(i + 1) << 40) | key;
    for (unsigned slot = hash_pair(m.left, m.right) & storage->pair_mask;;
         slot = (slot + 1) & storage->pair_mask) {
      uint64_t current = 0;
      if (__atomic_compare_exchange_n(&storage->pairs[slot], &current, value, 0,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        break;
      if ((current & PAIR_KEY_MASK) == key) {
        bad = 1;
        break;
      }
    }
    /* Every internal two-byte boundary in a merged token either lies in
     * one of its pieces or is this join. Include joins, plus single UTF-8
     * symbols (never split by the encoder). */
    __atomic_store_n(&storage->boundary[vocab[ends[m.left + 1] - 1]][vocab[ends[m.right]]], 0,
                     __ATOMIC_RELAXED);
  }
  }
  if (bad)
    return -1;
  storage->space_after_letter = 1;
  for (int a = 'A'; a <= 'Z'; a++)
    storage->space_after_letter &= storage->boundary[a][' '] &
                                  storage->boundary[a + ('a' - 'A')][' '];
  for (int a = 0; a < 128; a++)
    if (storage->ascii[a] < 0)
      storage->ascii[a] = storage->bytes[a];
  for (int a = 0; a < 128; a++)
    for (int b = 0; b < 128; b++)
      storage->ascii_pair[a][b] =
          rank_of(storage, storage->ascii[a], storage->ascii[b]);
  return 0;
}
