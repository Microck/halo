# Native Harmony tokenization for GPT-OSS

Track `opt-gpt-oss`. Team lead @Microck. Model `openai/gpt-oss-20b`.

Five interleaved runs on 16 pinned CPUs raised throughput from 3,439,154.3 to 211,590,164.2 text-tokens/s (61.524×) on 100,000 pinned FineWeb-Edu documents and 100,674,116 tokens. Measured commit `8640a6fbbc6e6a2a7547833a3fc1643899d4a33d`.

On the same host, against the previous measured implementation `6c400c07`, the official direct comparison returned 1.3587×. Both revisions were then compared to stock HF back to back. The previous implementation measured 44.673× and the new implementation 61.524×, a 37.72% increase in the stock-relative score. All four checks passed in each comparison. The previous implementation measured 44.012× on a Modal host. Stock and native rates both vary across hosts.

## Implementation

A reproducible, generic x86-64 library contains the Harmony byte encoder, vocabulary reader and Arrow page compactor. It is compiled from the three included C sources using scripts/build-harmony-cpu.sh. Its instructions target baseline x86-64, including SSE2; it uses POPCNT only after a runtime CPU check. Each tokenizer builds fresh vocabulary and merge tables from its own tokenizer.json and owns its Unicode pages and special tokens. Up to eight threads read the vocabulary and merges in parallel while the dataset loads; a range that cannot be split exactly is read again on one thread. Rows are encoded in blocks of about 256 KB on all workers, then each Arrow chunk is compacted in place. A piece of up to sixteen bytes that is a whole vocabulary entry is found by direct lookup. Other pieces of up to 64 bytes merge with a short array pass, and longer pieces merge with a heap ordered by rank and position, which applies the same merges as Hugging Face. Groups of sixteen merge ranks cover common symbol pairs present in the supplied model. Each worker keeps a bounded cache of recent pieces for one encoding call; a cache hit requires equal bytes. Lookup tables use 2 MiB aligned memory with transparent huge pages requested. The library stores no tokenizer tables, corpus data or results between launches. The ASCII scanner preserves Harmony’s three-digit grouping, capitalization, contractions and Unicode boundaries. A null text row encodes as an empty row, which Halo rejects exactly as it does with Hugging Face. A large_string column is read through 32-bit offsets when each chunk fits. Unsupported tokenizer layouts use Hugging Face.

The reproducible CPU library and grouped merge ranks draw on the team's Inkling tokenization entry. This implementation makes the Harmony tokenizer state explicit, including the Unicode properties and special markers. Earlier Mistral and Meta techniques remain credited for ASCII scanning and Unicode restart boundaries.

## Rebuild the shipped library

The checkout ships harmony-cpu-x86_64.so (124,824 bytes), SHA-256 b9762decfdeb0c392ea14afbb704bedd409fa902929e8440f9dfb1596b87ecb2. From the repository root, run the command below with GCC 11.4.0 and GNU ld.bfd 2.38 (Ubuntu binutils). The script sets -march=x86-64 and -mtune=generic. The rebuild from committed sources produced the same SHA-256. The binary contains executable code and compiler constants. Vocabulary, merge ranks, Unicode pages and worker caches are allocated in memory at runtime. Loading the packaged encoder writes no files and starts no compiler. If it cannot load, the tokenizer can compile the same sources in a temporary directory. If native encoding is unavailable or the tokenizer layout is unsupported, Halo uses the installed Hugging Face tokenizer.

```sh
sh scripts/build-harmony-cpu.sh
```

## Verification

Every token ID, mask and row boundary matched Hugging Face on the pinned corpus and 4,130 adversarial rows. All 36 comparison recordings and four cold-rehearsal recordings had OMP_NUM_THREADS and RAYON_NUM_THREADS unset. A separate audit with 26 generated corpora (web, code, Unicode from every plane, long documents, nulls, dictionary pages, large_string, several Parquet encodings) matched Hugging Face with no mismatched rows. On the corpus of only empty rows, both implementations raised the same error.

[Official result](artifacts/result.json) · [Direct comparison](artifacts/previous-best.json) · [Same-host bank](artifacts/same-host-bank.json) · [Cold rehearsal](artifacts/cold-rehearsal.json)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## Platforms used

Brev provided one NVIDIA H100 PCIe host (AMD EPYC 9554 64-Core Processor). The comparisons and the cold rehearsal ran there in the public Halo Hopper 1.3.0 image with 16 CPUs pinned through Docker, and nvidia-smi recorded the GPU. The tokenizer ran on host CPUs. Modal ran the CPU screens of each change, the hidden-data audits and a CPU-only Hugging Face parity check with the unit tests, all in the same public image.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
