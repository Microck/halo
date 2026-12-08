# Native Harmony tokenization for GPT-OSS

Track `opt-gpt-oss`. Team lead @Microck. Model `openai/gpt-oss-20b`.

Five interleaved runs on 16 pinned CPUs raised throughput from 3,752,512.1 to 165,154,721.7 text-tokens/s (44.012×) on 100,000 pinned FineWeb-Edu documents and 100,674,116 tokens. Measured commit `6c400c07fa221409c07bcbac35747dd870d9abaf`.

Against the previous measured implementation `8866c17d`, the official direct comparison returned 1.1272×. A second allocation compared both revisions to stock HF. The previous implementation measured 36.570× and the new implementation 44.012×, a 20.35% increase in the stock-relative score. All four checks passed in each comparison. The previous revision measured 38.062× on a separate host. An earlier implementation (495365ab) measured 40.792× on another host. Stock and native rates both vary across hosts.

## Implementation

A reproducible, generic x86-64 library contains the Harmony byte encoder, vocabulary reader and Arrow page compactor. It is compiled from the three included C sources using scripts/build-harmony-cpu.sh. Its instructions target baseline x86-64. Each tokenizer builds fresh vocabulary and merge tables from its own tokenizer.json and owns its Unicode pages and special tokens. Each encoding call allocates its worker caches. The library stores no tokenizer tables, corpus data or results between launches. The ASCII scanner preserves Harmony’s three-digit grouping, capitalization, contractions and Unicode boundaries. Unsupported tokenizer layouts use Hugging Face.

The reproducible CPU-library technique is shared with the team's Inkling tokenization entry. This implementation makes the Harmony tokenizer state explicit, including the Unicode properties and special markers. Earlier Mistral and Meta techniques remain credited for ASCII scanning and Unicode restart boundaries.

## Rebuild the shipped library

The checkout ships harmony-cpu-x86_64.so (26,520 bytes), SHA-256 03cbbf0052460b8658251f8ae06be1f6010179c7503172a18ade6e9daebef5a2. From the repository root, run the command below with GCC 11.4.0 and GNU ld.bfd 2.38 (Ubuntu binutils). The script sets -march=x86-64 and -mtune=generic. The rebuild from committed sources produced the same SHA-256. The binary contains executable code and compiler constants. Vocabulary, merge ranks, Unicode pages and worker caches are allocated in memory at runtime. Loading the packaged encoder writes no files and starts no compiler. If it cannot load, the tokenizer can compile the same sources in a temporary directory. If native encoding is unavailable or the tokenizer layout is unsupported, Halo uses the installed Hugging Face tokenizer.

```sh
sh scripts/build-harmony-cpu.sh
```

## Verification

Every token ID, mask and row boundary matched Hugging Face on the pinned corpus and 4,130 adversarial rows. All 36 comparison recordings and four cold-rehearsal recordings had OMP_NUM_THREADS and RAYON_NUM_THREADS unset.

[Official result](artifacts/result.json) · [Direct comparison](artifacts/previous-best.json) · [Same-host bank](artifacts/same-host-bank.json) · [Cold rehearsal](artifacts/cold-rehearsal.json)

## Reproduce

```bash
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5
```

## Platforms used

Modal ran the CPU16 comparisons in the public Halo Hopper 1.3.0 image. Both sides of each comparison ran in one allocation. The comparison runs requested H100 on Modal. Modal may place such requests on H200 hardware, and the CPU16 kit does not record the physical GPU model. The exact comparison devices could not be verified retrospectively. The separate cold rehearsal requested H100! and nvidia-smi on that worker confirmed NVIDIA H100 80GB HBM3. The tokenizer ran on host CPUs. CPU-only validation checked Hugging Face parity. The local CPU8 host screened the shared techniques.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
