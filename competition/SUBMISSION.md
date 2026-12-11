# Native Harmony tokenization for GPT-OSS

Track `opt-gpt-oss`. Team lead @Microck. Model `openai/gpt-oss-20b`.

Five interleaved runs on 16 pinned CPUs raised throughput from 4,102,593.4 to 329,220,467.3 text-tokens/s (80.247×) on 100,000 pinned FineWeb-Edu documents and 100,674,116 tokens. Measured commit `9c551417907b4b4cac6b24708bf25ea91004660f`.

In the same container, against the previous measured implementation `8640a6fb`, the official direct comparison returned 1.3766×. Both revisions were then compared to stock HF back to back. The previous implementation measured 58.010× and the new implementation 80.247×, a 38.33% increase in the stock-relative score. All four checks passed in each comparison. The previous implementation measured 61.524× on a Brev H100 PCIe host. Stock and native rates both vary across hosts.

## Implementation

A reproducible, generic x86-64 library contains the Harmony byte encoder, vocabulary reader and Parquet page reader. It is compiled from the three included C sources using scripts/build-harmony-cpu.sh. Its instructions target baseline x86-64, including SSE2; it uses POPCNT only after a runtime CPU check. Each tokenizer builds fresh vocabulary and merge tables from its own tokenizer.json and owns its Unicode pages and special tokens. Up to eight threads read the vocabulary and merges in parallel while the dataset loads; a range that cannot be split exactly is read again on one thread. One call without the GIL parses the Parquet v1 page headers, decodes Snappy and compacts the text pages on all workers, so decoding starts while the model is still loading. Any file it does not recognize goes to the ordinary Parquet reader. Rows are encoded in blocks of about 256 KB on all workers. For ASCII text, SSE2 byte-class masks over a 64-byte window give every Harmony piece start; only starts that text past the window cannot change are taken, and the scalar splitter handles the rest. A window whose first twelve bytes hold a non-ASCII byte goes straight to the scalar splitter, since it would decide little. A piece of up to sixteen bytes that is a whole vocabulary entry is found by direct lookup. Other pieces of up to 64 bytes merge with a short array pass, and longer pieces merge with a heap ordered by rank and position, which applies the same merges as Hugging Face. Groups of sixteen merge ranks cover common symbol pairs present in the supplied model. Each worker keeps a bounded cache of recent pieces, and a write-once table that all workers of one launch share holds merge results; a hit requires equal bytes. Lookup tables use 2 MiB aligned memory with transparent huge pages requested through madvise. The Modal container exposes no transparent huge pages (gVisor), so the measured run used 4 KiB pages; the request stays for virtual machines that grant it. The library stores no tokenizer tables, corpus data or results between launches. The ASCII scanner preserves Harmony’s three-digit grouping, capitalization, contractions and Unicode boundaries. A null text row encodes as an empty row, which Halo rejects exactly as it does with Hugging Face. A large_string column is read through 32-bit offsets when each chunk fits. Unsupported tokenizer layouts use Hugging Face.

The reproducible CPU library and grouped merge ranks draw on the team's Inkling tokenization entry. This implementation makes the Harmony tokenizer state explicit, including the Unicode properties and special markers. Earlier Mistral and Meta techniques remain credited for ASCII scanning and Unicode restart boundaries.

## Rebuild the shipped library

The checkout ships harmony-cpu-x86_64.so (133,016 bytes), SHA-256 4c3e377017835c8e709749d92b7bc5420c77fb9686e3af8e57d02e41ec2b92eb. From the repository root, run the command below with GCC 11.4.0 and GNU ld.bfd 2.38 (Ubuntu binutils). The kit image has no gcc-11, so run the script in `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb` after `apt-get update && apt-get install -y gcc-11 binutils`; there it rebuilds the shipped .so byte for byte. The script sets -march=x86-64 and -mtune=generic. The rebuild from committed sources produced the same SHA-256. The binary contains executable code and compiler constants. Vocabulary, merge ranks, Unicode pages and worker caches are allocated in memory at runtime. Loading the packaged encoder writes no files and starts no compiler. If it cannot load, the tokenizer can compile the same sources in a temporary directory. If native encoding is unavailable or the tokenizer layout is unsupported, Halo uses the installed Hugging Face tokenizer.

```sh
sh scripts/build-harmony-cpu.sh
```

## Verification

Every token ID, mask and row boundary matched Hugging Face on the pinned corpus and 4,130 adversarial rows. A seeded set of 50,000 generated rows (171,269,624 tokens, seed 20261211) matched Hugging Face through both the shipped library and an AddressSanitizer and UndefinedBehaviorSanitizer build, with no sanitizer report: characters that grow under NFC or NFKC normalization, such as U+0F76 repeated, long runs of one code point, empty and whitespace-only rows, text that looks like special tokens, rows at the length limit, and random code points from every Unicode plane, in 4,758 tables of one to 4,000 rows, 3,734 of them single-row tables. All 4,028 tables that held malformed UTF-8 raised the decode error. Five tables with null rows gave the same result as Hugging Face. All 36 comparison recordings and four cold-rehearsal recordings had OMP_NUM_THREADS and RAYON_NUM_THREADS unset. A separate audit with 26 generated corpora (web, code, Unicode from every plane, long documents, nulls, dictionary pages, large_string, several Parquet encodings and page sizes) matched Hugging Face with no mismatched rows. On the corpus of only empty rows, both implementations raised the same error.

[Official result](artifacts/result.json) · [Direct comparison](artifacts/previous-best.json) · [Same-host bank](artifacts/same-host-bank.json) · [Cold rehearsal](artifacts/cold-rehearsal.json)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## Platforms used

Modal provided one container with an NVIDIA H100 80GB HBM3 on a 32-vCPU Intel host. The three comparisons and the cold rehearsal ran there, back to back, in the public Halo Hopper 1.3.0 image with the tokenizer on 16 pinned CPUs, and nvidia-smi recorded the GPU. The four cold-rehearsal launches took 214.1 seconds including preparation. Modal also ran the CPU screens of each change, the hidden-data audits and a CPU-only Hugging Face parity check with the unit tests, all in the same public image.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
