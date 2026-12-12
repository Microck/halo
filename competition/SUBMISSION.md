# GPT-OSS LoRA step time and native Harmony tokenization

Track `opt-gpt-oss` · Category `sft-step-time` · Team lead: @Microck · Branch `opt/gpt-oss-native-tokenization`

This entry holds two changes that touch disjoint code. The judged one cuts the step time of GPT-OSS 20B LoRA training by reusing frozen expert projections when checkpointed layers replay their forward pass. The second, a native Harmony tokenizer, has its own section and its own CPU measurement below.

## SFT step time

On one H100 PCIe, LoRA training of `unsloth/gpt-oss-20b-BF16` gained 1.042× in throughput: the geometric mean over 12 labels, with a gain inside a label's noise margin counted as 1, as the kit counts it. Without that rule the geometric mean gain is 1.052×. The stock geometric mean was 8,320.0 tokens/s, which the counted gain raises to 8,667.3 tokens/s. At 4,096 tokens and batch 1 the median rose from 9,749.9 to 11,335.9 tokens/s. Every batch digest and all three loss checks passed at every label, and peak allocated memory was 72.229 GiB on both sides. [Result](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/competition/artifacts/sft/result.json) · [Six launches](https://github.com/Microck/halo/tree/433b120d371f9bc4127caae364d9f496765c4bf6/competition/artifacts/sft) · [Point checks](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/competition/artifacts/sft/checked.json) · [Loss verdict](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/competition/artifacts/sft/loss-verdict.txt) · [Variation](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/competition/artifacts/sft/variation.json)

| Label | Stock tokens/s | This release tokens/s | Gain | Counted gain | Cached GiB |
|---|---:|---:|---:|---:|---:|
| 1,024 × 1 | 4,105.3 | 4,341.0 | 1.0574× | 1.0000× | 1.58 |
| 1,024 × 32 | 11,582.9 | 12,205.4 | 1.0537× | 1.0537× | 18.98 |
| 2,048 × 1 | 7,893.7 | 8,346.4 | 1.0574× | 1.0000× | 3.16 |
| 2,048 × 32 | 11,120.8 | 11,281.9 | 1.0145× | 1.0145× | 9.84 |
| 4,096 × 1 | 9,749.9 | 11,335.9 | 1.1627× | 1.1627× | 6.33 |
| 4,096 × 16 | 10,593.7 | 10,722.5 | 1.0122× | 1.0122× | 9.84 |
| 8,192 × 1 | 9,524.7 | 10,806.5 | 1.1346× | 1.1346× | 12.66 |
| 8,192 × 12 | 9,611.3 | 9,621.3 | 1.0010× | 1.0000× | 0.00 |
| 16,384 × 1 | 8,229.5 | 9,116.5 | 1.1078× | 1.1078× | 23.91 |
| 16,384 × 6 | 8,223.5 | 8,246.2 | 1.0028× | 1.0000× | 0.00 |
| 32,768 × 1 | 6,402.9 | 6,614.2 | 1.0330× | 1.0330× | 18.98 |
| 32,768 × 3 | 6,433.4 | 6,434.2 | 1.0001× | 1.0000× | 0.00 |

Each value is the median of three launches per side. Each launch timed updates 3 to 6 of each label. The kit's batch search set the largest batch that fit stock at each length, and both sides ran that batch.

## Step-time change

Halo checkpoints each GPT-OSS decoder layer, so backward runs the layer's forward pass again, including the three grouped matmuls of the frozen expert bank. `FrozenExpertCheckpoint` in `halo/kernels/grouped_mm.py` wraps that checkpoint. During the first forward pass it keeps the output of each frozen expert matmul while the outputs fit a shared byte budget. During replay the matmul returns the kept output instead of computing it again, and backward still computes the input gradient from the saved operands. The experts are frozen, so no weight gradient changes. Replay frees each output as it uses it, and a check raises an error if the experts are replayed in a different order. The measured workload sets the budget after the first update of each label: 80% of the memory left above that update's peak once 4 GiB is held back.

The policy requires one device, frozen and unsharded experts, and the same routing in the forward pass and its replay. Halo's standard recipes keep their original checkpointing; the measured workload installs the policy itself. Memory grows at shapes with free memory, for example from 44.66 to 68.56 GiB at 16,384 tokens and batch 1. The three largest-batch labels at 8,192 tokens and above had no memory to spare and cached nothing.

## Numerical behavior

All six launches started from the adapter digest `97e762e307b99f81`, and all 72 batch digests per launch matched the first stock launch (SHA-256 `cf689f9c2874b34ed27420ba4ab7c49a797aba9bcd6a72f279a1b5eab6c20a6e` over its ordered list). First-update losses were identical in all launches. The largest relative difference in mean loss over updates 2 to 6 was 0.2624%. Rejudging the saved data with the unmodified kit code gave the same verdict.

Final adapter hashes differ between any two launches, including two stock launches on identical batches, because pre-clip gradient norms already differ on the first update, before any output is kept. At 2,048 tokens and batch 1, update 6 of the first optimized launch had a pre-clip gradient norm of 34.88, against 14.13 to 17.82 in the other five launches. All norms were finite and clipped to 1, and that label's loss checks passed. This entry makes no bitwise gradient claim.

## Step-time reproduction

Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

The judged command is `run.command` in `competition/submission.yaml`. It runs from the repository root of either checkout and imports only modules that exist at the base commit. It renders the first 2,048 pinned UltraChat conversations, loads the model once and times updates 3 to 6 of 4,096 tokens at batch 1. It installs the policy only when `halo.kernels.grouped_mm` provides it, so the base checkout runs stock checkpointing. It sets no thread variables. The sweep, in `sweep.py`, set the OMP, MKL, OpenBLAS, Rayon, NumExpr, Inductor and Halo torch thread counts to 1 and `TOKENIZERS_PARALLELISM` to false in the launches of both sides; the command keeps only the sweep's limit of at most four dataset map workers, which its preparation step reads.

```bash
repro=$(python -c 'import yaml; print(yaml.safe_load(open("competition/submission.yaml"))["run"]["command"])')
bash -c "$repro"
```

`run.minutes` is 3.5. That is an estimate, not a timed run of the command: the first stock launch of the sweep reached its first 4,096 × 1 result 209 s after it started, including the model download, and the command does only that point.

The full sweep needs the stock tree at `/workspace/base` and this tree at `/workspace/head`. From the latter, with a fresh output directory:

```bash
timeout 4200s python scripts/benchmarks/gpt-oss-lora/sweep.py --base /workspace/base --out /workspace/gpt-oss-proof
```

| Input | ID | Revision |
|---|---|---|
| Model | `unsloth/gpt-oss-20b-BF16` | `cc89b3e7fd423253264883a80a4fa5abc619649f` |
| Dataset | `HuggingFaceH4/ultrachat_200k`, `train_sft` | `8049631c405ae6576f93f445c6b8166f76f5505a` |

The [workload file](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/scripts/benchmarks/gpt-oss-lora/workload.json) pins the recipe `gpt-oss-20b-sft-par-ep1`: BF16, FlashAttention 2 with neutralized sinks, Liger fused cross-entropy, Halo EP1, LoRA rank 16 and alpha 32 on q, k, v and o, fused AdamW at 1e-5, gradient clip 1, seed 42. The sweep ran launches in the order stock, this release, this release, stock, stock, this release, and took 2,823.4 s in all.

## Step-time host and scope

The sweep ran on one rented Brev H100 PCIe (81,559 MiB, 350 W, driver 595.91.07) with an Intel Xeon Platinum 8352Y, restricted to its first 16 CPUs, in the image above. It is a single host and a single GPU model. [Hardware](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/competition/artifacts/sft/hardware.txt) · [Session](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/competition/artifacts/sft/session.txt)

The sweep compared stock `db5cca3f2f529557a50dc9c76d116469dfbbdb32` with stock plus the step change. This release's tree, which also holds the tokenizer, was not timed on a GPU. The two changes touch disjoint files:

- Step time: `halo/kernels/grouped_mm.py`, `scripts/benchmarks/gpt-oss-lora/` (`measure.py`, `sweep.py`, `workload.json`) and `tests/cpu/kernels/test_frozen_expert_checkpoint.py`.
- Tokenization: `halo/data/preprocessed/` (`harmony-bpe.c`, `harmony-vocabulary.c`, `harmony-tables.h`, `harmony-unicode.h`, `harmony_bpe.py`, `harmony-cpu-x86_64.so`, `parquet-text.c`, `parquet_text.py`, `tokenization.py`, `prepare_dataset_tool.py`), `halo/data/pipeline/` (`rejected_rows.py`, `text_rows.py`), `scripts/build-harmony-cpu.sh`, `scripts/generate-harmony-unicode.py`, `scripts/benchmarks/validate-harmony-bpe.py` and two tests under `tests/cpu/data/`.

The timed updates run on token IDs prepared before timing starts. The SFT rows are chat conversations, which the native tokenizer does not handle. On CPU, the judged command's preparation step produced byte-identical arrays at all six lengths on stock and on this tree, and those arrays reproduce all 432 batch digests recorded in the six GPU launches.

## Tokenization

These measurements come from the tokenizer's own gate, before the step change. In this section, this release means the tokenizer commit measured there, `56e4c8f5`, described under Tokenizer changes.

On 100,000 pinned FineWeb-Edu documents (100,674,116 tokens), throughput rose from 4,522,811.5 to 433,352,365.0 text-tokens/s (95.815×), the lower of two same-host pairs. The median scored interval fell from 22.259 s to 0.232 s, and the median launch to exit from 38.7 s to 16.4 s. Five interleaved repeats per side passed the input, batch digest, cold-launch and whole-launch checks in all four comparisons. OMP_NUM_THREADS and RAYON_NUM_THREADS were unset in all 48 comparison recordings and all four cold launches. [Official receipt](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/result.json) · [Pairs](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/paired-runs.json) · [Environments](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/env-audit.json)

Both pairs ran in one Modal H100 container. Each pair measured the previous release (`9c551417`) and this release against stock, each comparison with its own stock run. The first pair ran the previous release first; the second ran this release first. The table gives two ratios for each pair: this release's gain over stock divided by the previous release's, and this release's head throughput divided by the previous release's. They differ because each comparison has its own stock run, and neither isolates the encoder, since the scored interval also covers tokenizer construction, sample loading and filtering. Two paired observations do not establish statistical significance. The previous release's 80.247× came from an earlier container, and the stock-relative ratio moves with the host. [Previous release on this host](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/same-host-preceding-encoder.json) · [Second pair](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/repeat-result.json)

| Pair | Ran first | Previous release | This release | Gain ratio | Head throughput ratio |
|---|---|---:|---:|---:|---:|
| 1 | Previous release | 80.006× | 95.815× | +19.76% | +26.77% |
| 2 | This release | 82.196× | 97.551× | +18.68% | +19.21% |

## Tokenizer changes

Each encoder block is one Arrow batch. The column is cut into blocks of at least 256 KB of text, sized so that each worker gets at most about eight of them, and each block writes its token IDs and row offsets into its own region of one buffer. Arrow list arrays wrap those regions directly, so no pass moves the token IDs after encoding. A row the native encoder declines is encoded by Hugging Face into the same region, and the block resumes after it.

The row filter asks Arrow once, for the whole column, whether every row has a nonzero first mask element, and checks masks row by row only when that fails or a mask is null.

Each thread of the native Parquet reader decodes two Snappy pages in alternation, each with its own input and output cursor, so one page's next tag load can proceed while the other page copies its bytes. Literals and non-overlapping copies of at most 16 bytes take a table-driven fast path. The reader runs on min(pages, CPUs, map workers) threads. While it decodes the text pages, a pool of min(2, map workers) threads reads the other columns and any dictionary-encoded prefix through Arrow, so a row with one map worker runs one helper.

Measured commit `56e4c8f508b21b289bdf5886d8676675f1b702bb`. The release commit `bbfbb79c7ab02f964a62eaad1fc0fd24d72eec05` adds one line to that: the helper pool size in halo/data/preprocessed/parquet_text.py changed from 2 to min(2, map workers). With 16 map workers, as on this row, both commits start 16 OpenMP threads and 2 helpers, and the shipped library is the same file. With one map worker the release starts one of each. The release tree gave the same 100,000-row output, content SHA-256 `ea1f4b362cba9fb02f5bdd1b1b4f13241bd0a8a33cf168711b65f74480ceb70c`, as the measured commit.

## Tokenizer implementation

The rest comes from the previous release. One prebuilt generic x86-64 library holds the Harmony byte encoder, the vocabulary reader and the Parquet page reader. Each tokenizer builds fresh vocabulary and merge tables from its own tokenizer.json on up to eight threads while the dataset loads. For ASCII text, SSE2 byte-class masks over a 64-byte window give every Harmony piece start, and a window whose first twelve bytes hold a non-ASCII byte goes to the scalar splitter. A piece of up to sixteen bytes that is a whole vocabulary entry is found by direct lookup; other pieces merge with a short array pass, or with a heap ordered by rank and position for pieces over 64 bytes, which applies the same merges as Hugging Face. Each worker keeps a bounded cache of recent pieces, and a write-once table shared by the workers of one launch holds merge results; a hit requires equal bytes. The library stores no tokenizer tables, corpus data or results between launches. A null text row encodes as an empty row, which Halo rejects exactly as it does with Hugging Face. Unsupported tokenizer layouts use Hugging Face.

The reproducible CPU library, its isolated tables and the grouped merge ranks draw on the team's Inkling tokenization work, and the packed Arrow output and Parquet page reader on the team's Mistral Small 4 implementation. The byte-ID and contraction handling, the independent native builds and the direct short-piece lookup draw on the team's Meta tokenization work, and the ASCII scanning and Unicode restart boundaries on earlier Mistral and Meta techniques.

## Tokenizer correctness

Every token ID, mask and row boundary matched Hugging Face on the 100,000 pinned rows and on 4,130 adversarial rows (302,699 tokens), once with the shipped library and once with an AddressSanitizer and UndefinedBehaviorSanitizer build, which reported nothing. A seeded set of 50,000 generated rows (171,269,624 tokens, seed 20261211) matched through both builds with no sanitizer report: characters that grow under NFC or NFKC normalization, long runs of one code point, empty and whitespace-only rows, text that looks like special tokens, rows at the length limit and random code points from every Unicode plane, in 4,758 tables of one to 4,000 rows, 3,734 of them single-row tables. All 4,028 tables that held malformed UTF-8 raised the decode error, and five tables with null rows gave the same result as Hugging Face. A further 200,000 generated rows (seed 7, 11,130,117 tokens) matched IDs and masks exactly. [Differential](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/differential.txt)

An audit on 26 generated Parquet layouts (web, code, math, chat, markers, logs, Unicode, long documents, empty and null rows, dictionary, v2 and delta encodings, zstd, uncompressed, multiple row groups, very large pages and large_string) found no mismatched row against stock through the kit's tokenize stage. On the layout of only empty rows, both sides raised the same error.

## Tokenizer reproduction

Image: `public.ecr.aws/whitecircle/halo:hopper-1.3.0`

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-tokenization-cpu16
```

The command runs on both checkouts. Four fresh launches in the gate container, alternating the measured commit and stock, each from an empty scratch directory and model cache, took 107, 143, 106 and 127 s including the model download, and 501 s including checkouts. All four produced the batch digest `492a3649e34aa05aa6c7eeb5086016042327a2ca041d9c5bd531457dc9043e58`, the same as the previous release. [Cold rehearsal](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/cold.json)

The row is `gpt-oss-20b-tokenization-cpu16` with config `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml` and 16 map workers. It reads the first 100,000 documents of the pinned dataset file.

| Input | ID | Revision |
|---|---|---|
| Dataset | `HuggingFaceFW/fineweb-edu`, `sample-10BT`, `sample/10BT/000_00000.parquet` | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| Model | `openai/gpt-oss-20b` | `6cee5e81ee83917806bbde320786a8fb61efebee` |

The prebuilt library `halo/data/preprocessed/harmony-cpu-x86_64.so` (137,112 bytes) has SHA-256 `3fe09888fea9445867656ccab191c789e774262ad4acaf523fd5c76f930cf874`. `sh scripts/build-harmony-cpu.sh` rebuilds it byte for byte with gcc-11 11.4.0 and binutils 2.38, using `-march=x86-64 -mtune=generic`. The kit image has no gcc-11, so run the script in `ubuntu:22.04@sha256:b000e69a50ff940390233025e7a337fb8469b509e2334fa4d018ac30f3e18cdb` after `apt-get update && apt-get install -y gcc-11 binutils`. The library contains code and compiler constants only. If it cannot load, the tokenizer compiles the same sources in a temporary directory.

```sh
sh scripts/build-harmony-cpu.sh
```

Sources: [branch](https://github.com/Microck/halo/tree/opt/gpt-oss-native-tokenization) · [submission.yaml](https://github.com/Microck/halo/blob/433b120d371f9bc4127caae364d9f496765c4bf6/competition/submission.yaml) · [build script](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/scripts/build-harmony-cpu.sh)

## Platforms used

Brev hosted the single-H100 SFT step-time sweep described under Step-time host and scope. Brev is not a partner track.

Modal ran both comparison pairs and the four-launch cold rehearsal in one H100 container with 16 pinned CPUs, in the public Halo Hopper 1.3.0 image. nvidia-smi in that container reported one NVIDIA H100 80GB HBM3, and lscpu reported 16 CPUs, one thread per core and the model name as unknown. The CPU16 kit records gpu_name as null. Modal CPU-only containers ran the screens, the Hugging Face differential, the sanitizer runs, the generated-row checks and the 26-layout audit in the same image.

The gate ran as one Modal function on that image with 16 CPUs and one H100. It cloned the public upstream repository, fetched the two commits, checked that neither changes `scripts/benchmarks/reference`, removed `OMP_NUM_THREADS`, `RAYON_NUM_THREADS` and Hugging Face tokens from the environment, and checked out each side detached before its run. In each pair it ran `python scripts/benchmarks/reference/compare.py run gpt-oss-20b-tokenization-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 5` on each release, and the cold rehearsal ran the reproduce command four times from empty scratch and model caches. [Comparison receipt](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/result.json) · [Cold receipt](https://github.com/Microck/halo/blob/71859d9a6b393d7375b1fde4466900c7c7560cc6/competition/artifacts/cold.json)

The tokenization row runs on CPUs only, and its kit records no GPU; this entry's `run.hardware` names the H100 of the judged step-time command. Every tokenization comparison ran on 16 pinned CPUs (CPUs 0 to 15, one thread per core) of a Modal H100 container, with the row's 16 map workers. lscpu there reported the CPU model name as unknown.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Microck, 2026-12-03
