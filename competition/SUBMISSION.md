# Native Tekken tokenization for Nemotron 3.5 Lightning on 16 CPUs

Track: opt-nemotron. Category: tokenization. Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. Team lead: @Microck. Submission branch: `opt/nemotron-native-tokenization`.

On 100,000 pinned FineWeb-Edu documents (104,641,092 tokens), throughput rose from 4,217,210.5 to 337,682,406.5 text-tokens/s (80.072×), the lower of two same-host pairs. The median scored interval fell from 24.813 s to 0.310 s, and the median launch to exit from 43.8 s to 19.1 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks in all four comparisons. OMP_NUM_THREADS and RAYON_NUM_THREADS were unset in all 48 comparison recordings and all four cold launches. [Official receipt](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/result.json) · [Pairs](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/paired-runs.json) · [Environments](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/env-audit.json)

Both pairs ran in one Modal H100 container. Each pair measured the previous release (`f5e4d009`) and this release against stock, each comparison with its own stock run. The first pair ran the previous release first; the second ran this release first. The table gives two ratios for each pair: this release's gain over stock divided by the previous release's, and this release's head throughput divided by the previous release's. They differ because each comparison has its own stock run, and neither isolates the encoder, since the scored interval also covers tokenizer construction, sample loading and filtering. In the first pair they point in opposite directions: this release's throughput was 2.42% below the previous release's, and its stock run was slower still (4,217,210.5 against 4,574,849.9 text-tokens/s), so its gain over stock was higher. Two paired observations do not establish statistical significance. The previous release's 43.875× came from an earlier container, and the stock-relative ratio moves with the host. [Previous release on this host](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/same-host-preceding-encoder.json) · [Second pair](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/repeat-result.json)

| Pair | Ran first | Previous release | This release | Gain ratio | Head throughput ratio |
|---|---|---:|---:|---:|---:|
| 1 | Previous release | 75.647× | 80.072× | +5.85% | -2.42% |
| 2 | This release | 77.649× | 86.535× | +11.44% | +7.59% |

## What changed

The table build, the merges reader and the Parquet page decoder below are common code with the team's Mistral Small 4 tokenization release. Apart from `tekken.py` and part of `tekken-native.c`, which hold each release's encoding schedule, the two branches carry the same native sources, written once and measured on each row separately. The releases differ in how they schedule encoding: this one encodes fixed blocks on one OpenMP team, and the Mistral release cuts the column into chunks of shrinking size for Python worker threads.

The merge table is built by spelling. ByteLevel spellings are unique and join without a separator, so each merge resolves to its two parent symbols and its result in symbol space while the encoder builds its byte tables, and every match compares the whole string. The merges array of tokenizer.json, about two thirds of it indentation, is parsed in slices on up to min(3, map workers, CPUs) threads: each slice starts at a guessed pair boundary, skips whitespace and copies string bytes 16 at a time with SSE2 compares, and the split is kept only when every slice ends exactly where the next begins. Any other outcome reads the array on one thread, so the accepted input does not change.

Encoding runs on the native library's OpenMP team. The column is cut into blocks of at least 256 KB of text, sized so that each map worker gets at most about eight of them, and workers take blocks largest first. Each block writes its token IDs and row offsets into its own region of one buffer and becomes one Arrow batch over that region. A row the native encoder declines is encoded by Hugging Face into the same region, and the block resumes after it.

Each thread of the native Parquet reader decodes two Snappy pages in alternation, each with its own input and output cursor, so one page's next tag load can proceed while the other page copies its bytes. Every pool stays within the map worker count: the reader runs on min(pages, CPUs, map workers) threads, the Arrow helper pool on min(2, map workers), the merge parse on at most min(3, map workers, CPUs) and the merge resolution on at most min(8, map workers, CPUs).

The rest comes from the previous release (f5e4d009): Tekken tables built from the supplied tokenizer at every launch, ASCII splitting 64 bytes at a time with SSE2 class masks, pieces resolved in batches of 128 with prefetched table probes, a write-once table of 2^21 slots through which workers share BPE results, special-token openers found sixteen bytes at a time, and the row filter that checks attention masks by column.

## Correctness

On 221018b3, whose encoder and reader the measured commit keeps, every token ID and mask matched Hugging Face on 10,661 adversarial rows (59,199 tokens), 261 nullable rows (5,754 tokens) and the 100,000 pinned rows (104,641,092 tokens), once with that commit's library and once with an AddressSanitizer and UndefinedBehaviorSanitizer build, which reported nothing. A seeded set of 56,549 generated rows (229,132,638 tokens, seed 20261211) matched through both builds; all 4,028 tables that held malformed UTF-8 raised the decode error, and the five tables with null rows matched Hugging Face. The measured commit limits the merge workers and helpers to the map worker count and ships library `eb9ac2f6b48d8ec5ec2b26b80d118f36e0f30c5e5a2b051d95f5a03800c1aa00`. With that library, the 100,000 pinned rows gave the same output (content SHA-256 `f6aa78075f564e8613b6ae08cf685a05d70a7bf597e2ace2ef23305636bce804`), 200,000 rows made to put character-class changes at every offset of a 64-byte window (seed 7, 13,894,277 tokens) matched IDs and masks exactly, and a sanitizer build of the table build and of a 31-page two-column decode at 1 and 16 workers matched exactly with no report. Traced on the Mistral Small 4 vocabulary, the table build starts 1, 2, 4 and 8 threads at map worker limits of 1, 2, 4 and 16, with the same table hash.

An audit on 26 generated Parquet layouts (web, code, math, chat, markers, logs, Unicode, long documents, empty and null rows, dictionary, v2 and delta encodings, zstd, uncompressed, multiple row groups, very large pages and large_string) found no mismatched row against stock through the kit's tokenize stage. On the layout of only empty rows, both sides raised the same error. [Differential](https://github.com/Microck/halo/blob/f3c1772497e5fb16cfe8ebd9a18cfad87130b6fa/competition/artifacts/differential.txt)

## Reproduce

Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

The command runs on both checkouts. Measured commit `f4ce9d029f0628e7cccd723ec73fd277d03e9feb`. Four fresh launches in the gate container, alternating the measured commit and stock, each from an empty scratch directory and model cache, took 202, 230, 202 and 222 s including the model download, and 879 s including checkouts. All four produced the batch digest `e99bb5cf221228326f0527ca462017846ec47e8267c6008ea42925fb0ae89ac5`, the same as the previous release. [Cold rehearsal](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/cold.json)

The row is `nemotron-3.5-lightning-tokenization-cpu16` with config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` and 16 map workers. It reads the first 100,000 documents of the pinned dataset file.

| Input | ID | Revision |
|---|---|---|
| Dataset | `HuggingFaceFW/fineweb-edu`, `sample-10BT`, `sample/10BT/000_00000.parquet` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| Model | `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` | `a9904d24bcc1d289a1950fa9d2b978c47cf903b9` |

The prebuilt library `halo/data/preprocessed/tekken-cpu-x86_64.so` (92,056 bytes) has SHA-256 `eb9ac2f6b48d8ec5ec2b26b80d118f36e0f30c5e5a2b051d95f5a03800c1aa00`. `sh scripts/build-tekken-cpu.sh` rebuilds it byte for byte with gcc-11 11.4.0 and binutils 2.38, using `-march=x86-64 -mtune=generic`. The kit image has no gcc-11, so run the script in `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb` after `apt-get update && apt-get install -y gcc-11 binutils`. If it cannot load, the same sources compile at load time.

```sh
sh scripts/build-tekken-cpu.sh
```

Sources: [branch](https://github.com/Microck/halo/tree/opt/nemotron-native-tokenization) · [submission.yaml](https://github.com/Microck/halo/blob/f3c1772497e5fb16cfe8ebd9a18cfad87130b6fa/competition/submission.yaml) · [build script](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/scripts/build-tekken-cpu.sh)

## Builds on

The Tekken encoder, its tables, the added-token handling and the Unicode class table come from the team's earlier Nemotron 3.5 releases at 4ed7ff842538599713780079ec6b2dce8e9f357e, 6de0bab8129dad2fa15a0428421d954001db2199 and f5e4d009f3fb67b30a67cd275983073178936c35. The 64-byte class-mask splitter, the batched vocabulary probes, the native Parquet page decoder and the shared table of BPE results follow the team's GPT-OSS encoder (release 9c551417), and the block scheduler, the Arrow batches over encoder regions and the paired Snappy decoder its commit 56e4c8f508b21b289bdf5886d8676675f1b702bb. The packed Arrow output and row filter come from the team's Mistral Small 4 tokenization release and the team's shared tokenizer engine (private repository).

## Platforms used

Modal ran both comparison pairs and the four-launch cold rehearsal in one H100 container with 16 pinned CPUs, in the public Halo Hopper 1.3.0 image. nvidia-smi in that container reported one NVIDIA H100 80GB HBM3, and lscpu reported 16 CPUs, one thread per core and the model name as unknown. The CPU16 kit records gpu_name as null. Modal CPU-only containers ran the screens, the Hugging Face differential, the sanitizer runs, the generated-row checks and the 26-layout audit in the same image.

The gate ran as one Modal function on that image with 16 CPUs and one H100. It cloned the public upstream repository, fetched the two commits, checked that neither changes `scripts/benchmarks/reference`, removed `OMP_NUM_THREADS`, `RAYON_NUM_THREADS` and Hugging Face tokens from the environment, and checked out each side detached before its run. In each pair it ran `python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5` on each release, and the cold rehearsal ran the reproduce command four times from empty scratch and model caches. [Comparison receipt](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/result.json) · [Cold receipt](https://github.com/Microck/halo/blob/9653d77a75c6ca4d6eb1475a6bc33ea55a7fe3b9/competition/artifacts/cold.json)

The row runs on CPUs only, so `run.hardware` is empty. Every comparison ran on 16 pinned CPUs (CPUs 0 to 15, one thread per core) of a Modal H100 container, with the row's 16 map workers. lscpu there reported the CPU model name as unknown.

## Limits

The measurement covers packed raw-text tokenization on the 16-CPU row: tokenizer construction, sample loading, encoding and filtering. Whole-launch timing also includes interpreter startup and digest verification. Training, other hardware and peak memory were not measured. The stock-relative ratio moves with the host's speed, which is why both pairs compare against the previous release in the same container.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
