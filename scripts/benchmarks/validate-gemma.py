"""Compare each Arrow token and mask with HF on adversarial text and a supplied Parquet corpus."""

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.gemma import PackedGemma, try_gemma
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_text import read_strings


def verify(table, tokenizer, native, config):
    dataset = Dataset(table)
    converted = try_gemma(dataset, native, config)
    if converted is None:
        raise ValueError("Native tokenizer did not accept the input schema or tokenizer.")
    reference = build_text_row_processor(
        tokenizer, config.max_length, config.text_field, config.append_eos, False, batched=True
    )
    count = 0
    for start in range(0, len(dataset), 256):
        rows = dataset[start : start + 256]
        expected = reference(rows)
        for name in ("input_ids", "attention_mask"):
            column = converted.data.column(name).slice(start, len(rows["text"]))
            gold = pa.chunked_array([pa.array(expected[name], type=column.type)])
            if not column.equals(gold):
                for i, (actual, wanted) in enumerate(zip(column, gold, strict=True)):
                    if not actual.equals(wanted):
                        raise AssertionError(f"Row {start + i} differs from HF in {name}.")
        count += sum(map(len, expected["input_ids"]))
    return len(dataset), count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("sample", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = PreprocessingConfig(
        model_name_or_path=str(args.model),
        mode="text",
        pack_sequences=True,
        text_field="text",
        append_eos=True,
        num_proc=args.workers,
    )
    native = PackedGemma.from_config(config, lambda: tokenizer)
    if native is None:
        raise ValueError("The supplied tokenizer does not have the Gemma layout.")
    adversarial = [
        "",
        " ",
        "\t" * 8192,
        "\r\n /\n",
        "0123456789٠١٢",
        "Ééǅ中🦣\u200d😀",
        "x" * 16384,
        "before<|turn>user\nhello<turn|>after",
        "▁▁a > </div> " + "9" * 999,
        *tokenizer.get_added_vocab(),
        tokenizer.apply_chat_template(
            [{"role": "user", "content": "quote <|tool> 🙂"}], tokenize=False, add_generation_prompt=True
        ),
        "a\x00b",
    ]
    rng = random.Random(18437)
    specials = sorted(tokenizer.get_added_vocab())
    fragments = [
        variant
        for token in specials
        for variant in (
            token,
            token[:-1],
            token[1:],
            token[: len(token) // 2],
            token.lower(),
            token.replace("|", "｜"),
        )
    ]
    fragments += [
        " ",
        "▁",
        "> </",
        "\r\n",
        "\t",
        "\x00",
        "\x01",
        "09",
        "１２３",
        "١٢٥",
        "中文",
        "𠮷",
        "क्",
        "é",
        "é",
        "한글",
        "👩🏾‍🔬",
        "🏳️‍🌈",
        "\u200b",
        "\u200d",
        "\U0010ffff",
        "\U000f1234",
        ".",
        '"',
        "<",
        "|",
        ">",
    ]
    for _ in range(4096):
        adversarial.append(
            rng.choice(["", " ", "  ", "\t", "▁"]) + "".join(rng.choices(fragments, k=rng.randrange(1, 64)))
        )
    for n in (1, 2, 15, 16, 29, 30, 31, 32, 63, 64, 65, 255, 256, 257, 1023, 1024, 1025, 8192):
        adversarial.extend(piece * n for piece in (" ", "▁", "\t", "\n", "7", "a", "界", "🙂"))
    adversarial.extend(["x" * 131072, " <|turn>user\n" * 8192, "▁ " * 16384])
    for _ in range(512):
        scalars = [rng.randrange(0x110000) for _ in range(rng.randrange(8, 96))]
        adversarial.append("".join(chr(cp) for cp in scalars if not 0xD800 <= cp <= 0xDFFF))
    for raw_config in (replace(config, pack_sequences=False), replace(config, mode="chat", pack_sequences=False)):
        if PackedGemma.from_config(raw_config, lambda: tokenizer) is not None:
            raise AssertionError("Truncated or chat preprocessing requires the Hugging Face tokenizer.")
    selected = Dataset(pa.table({"text": ["a", "b", "c"]})).select([2, 0])
    nullable = Dataset(pa.table({"text": [None, ""]}))
    for view in (selected, nullable):
        if try_gemma(view, native, config) is not None:
            raise AssertionError("The indexed or nullable view must use the ordinary row processor.")
    verify(pa.table({"text": adversarial[:35]}), tokenizer, native, replace(config, append_eos=False))
    # Arrow string arrays enforce valid UTF-8 before either tokenizer sees the row.
    try:
        pa.array(["\ud800"], type=pa.string())
    except (UnicodeEncodeError, pa.ArrowInvalid):
        pass
    else:
        raise AssertionError("Expected Arrow to reject an unpaired surrogate.")
    print("adversarial rows and tokens", verify(pa.table({"text": adversarial}), tokenizer, native, config))
    raw = read_strings(str(args.sample), pq.ParquetFile(args.sample))
    if not raw.equals(pq.read_table(args.sample), check_metadata=True):
        raise AssertionError("Parallel Parquet decode differs from the Arrow reference.")
    print("corpus rows and tokens", verify(raw, tokenizer, native, config))
