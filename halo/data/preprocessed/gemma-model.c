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
void release_model(GemmaModel *model) {
  if (!model)
    return;
  free(model->symbols);
  free(model->offsets);
  free(model->words);
  free(model->ranks);
  free(model->merges);
  free(model->special);
  free((void *)model->verified);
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
  if (nv <= 0 || nv > 0x1000000 || nm <= 0 || nm > 0x1000000)
    return -1;
  storage->word_mask = capacity_mask(nv);
  storage->rank_mask = capacity_mask(nm);
  storage->words = calloc(storage->word_mask + 1, sizeof(*storage->words));
  storage->ranks = calloc(storage->rank_mask + 1, sizeof(*storage->ranks));
  storage->offsets = malloc((size_t)(nv + 1) * sizeof(int));
  storage->symbols = malloc(ends[nv]);
  storage->merges = malloc((size_t)nm * sizeof(Merge));
  storage->special = calloc(nv, 1);
  storage->verified = calloc(nv, sizeof(*storage->verified));
  if (!storage->words || !storage->ranks || !storage->offsets ||
      !storage->symbols || !storage->merges || !storage->special ||
      !storage->verified)
    return -1;
  memcpy(storage->offsets, ends, (size_t)(nv + 1) * sizeof(int));
  memcpy(storage->symbols, vocab, ends[nv]);
  for (int id = 0; id < nv; id++) {
    unsigned hash = hash_text(vocab + ends[id], ends[id + 1] - ends[id]);
    unsigned slot = hash & storage->word_mask;
    while (storage->words[slot])
      slot = (slot + 1) & storage->word_mask;
    storage->words[slot] = (hash & TAG_MASK) | (unsigned)(id + 1);
  }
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
  int bad = 0;
#pragma omp parallel for num_threads(workers) reduction(| : bad)               \
    schedule(static)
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
  if (bad)
    return -1;
  for (int a = 0; a < 256; a++)
    for (int b = 0; b < 256; b++)
      storage->boundary[a][b] = (b & 0xc0) != 0x80;
  for (int i = 0; i < nm; i++) {
    Merge m = storage->merges[i];
    unsigned hash = hash_pair(m.left, m.right);
    unsigned slot = hash & storage->rank_mask;
    while (storage->ranks[slot]) {
      unsigned entry = storage->ranks[slot];
      if (!((entry ^ hash) & TAG_MASK)) {
        Merge prev = storage->merges[(entry & ID_MASK) - 1];
        if (prev.left == m.left && prev.right == m.right)
          return -1;
      }
      slot = (slot + 1) & storage->rank_mask;
    }
    storage->ranks[slot] = (hash & TAG_MASK) | (unsigned)(i + 1);
    /* Every internal two-byte boundary in a merged token either lies in
     * one of its pieces or is this join. Include joins, plus single UTF-8
     * symbols (never split by the encoder). */
    storage->boundary[vocab[ends[m.left + 1] - 1]][vocab[ends[m.right]]] = 0;
  }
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
