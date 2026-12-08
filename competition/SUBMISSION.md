# Native Harmony tokenization for GPT-OSS

Track `opt-gpt-oss`. Team lead @Microck. Model `openai/gpt-oss-20b`.

Five interleaved runs on 16 pinned CPUs raised throughput from 3,586,482.9 to 136,508,072.0 text-tokens/s (38.062×) on 100,000 pinned FineWeb-Edu documents and 100,674,116 tokens. Measured commit `8866c17dda56bf51c4ac7e4dcd1fda0d4d0be567`.

Against the previous measured implementation `495365ab`, the official direct comparison returned 1.0449×. A second allocation compared both revisions to stock HF. The previous implementation measured 35.731× and the new implementation 38.062×. All four checks passed in each comparison. The previous revision recorded 40.792× against stock HF on a separate H100 host. The baseline and native rates vary across hosts.

## Implementation

Harmony encodes complete ASCII pieces from their input bytes. It preserves the tokenizer’s groups of up to three digits, capitalization, contraction suffixes and whitespace rules. At a possible Unicode continuation it uses the Unicode splitter and resumes at a proven word boundary. The vocabulary and BPE ranks come from the supplied tokenizer. A worker keeps short exact-piece results for this launch and writes token IDs directly to Arrow. Byte pairs use direct ranks. Other pairs with both IDs below 2,048 use a bitmap and compact rank array. Larger pairs use a hash table that verifies both IDs.

The team shares the direct ASCII scanning technique across its tokenization entries. The Mistral encoder supplied the byte-span approach and Meta supplied the restart-boundary idea. This implementation adapts both to Harmony’s regex. Earlier shared Arrow and packed BPE work is credited in the manifest.

## Verification

Every token ID, mask and row boundary matched Hugging Face on the pinned corpus and 4,130 adversarial rows. All 36 comparison recordings and four cold-rehearsal recordings had OMP_NUM_THREADS and RAYON_NUM_THREADS unset.

[Official result](artifacts/result.json) · [Direct comparison](artifacts/previous-best.json) · [Same-host bank](artifacts/same-host-bank.json) · [Cold rehearsal](artifacts/cold-rehearsal.json)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## Platforms used

Modal ran the CPU16 comparisons and cold rehearsals with an attached H100 in the public Halo Hopper 1.3.0 image. The tokenizer ran on host CPUs. CPU-only runs checked Hugging Face parity. The local CPU8 host screened the shared techniques.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
