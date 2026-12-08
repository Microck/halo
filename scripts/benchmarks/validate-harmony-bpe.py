"""Compare each Arrow token and mask with HF on adversarial text and a supplied Parquet corpus."""

import argparse
import random
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.parquet_text import read_strings
from halo.data.preprocessed.harmony_bpe import PackedHarmonyBPE, try_harmony_bpe


def verify(table, tokenizer, native, config):
    dataset = Dataset(table)
    converted = try_harmony_bpe(dataset, native, config)
    if converted is None:
        raise ValueError("Native tokenizer did not accept the input schema or tokenizer.")
    reference = build_text_row_processor(
        tokenizer, config.max_length, config.text_field, config.append_eos, False, batched=True
    )
    count = 0
    for start in range(0, len(dataset), 256):
        rows = dataset[start : start + 256]
        expected = reference(rows)
        actual = converted.data.table.slice(start, len(rows["text"]))
        for name in ("input_ids", "attention_mask"):
            column = actual.column(name).combine_chunks()
            if not column.equals(pa.array(expected[name], type=column.type)):
                raise AssertionError(f"{name} differs from HF in rows {start} through {start + len(column) - 1}.")
        count += len(actual.column("input_ids").combine_chunks().flatten())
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
    native = PackedHarmonyBPE.from_config(config, lambda: tokenizer)
    if native is None:
        raise ValueError("The supplied tokenizer does not have the Harmony layout.")
    adversarial = [
        "",
        " ",
        "\t" * 8192,
        "\r\n /\n",
        "0123456789٠١٢",
        "Ééǅ中🦣\u200d😀",
        "x" * 16384,
        "before<|return|>after",
        "<|startoftext|>x<|endofprompt|>",
        "don't WE'LL you're She'ſ I'VE ĐI's",
        "123456789 ١٢٣۴۵६７",
        "<|start|>user<|message|>\n\nhello<|end|>",
        "a\x00b",
    ]
    rng = random.Random(2026)
    alphabet = "aBX0 9/'\r\n\t中ßſΩǅक्́🙂"
    adversarial.extend("".join(rng.choices(alphabet, k=rng.randrange(1, 150))) for _ in range(4096))
    # Chat requests delegate to HF, including its template and error behavior.
    for text in ("\ud800", "A\udfffB"):
        def direct(encoder):
            try:
                return encoder(text, add_special_tokens=False)["input_ids"]
            except (TypeError, ValueError, UnicodeError) as err:
                return type(err), str(err)
        assert direct(native) == direct(tokenizer)
    adversarial += ["a" + t + "b" for t in tokenizer.all_special_tokens]
    if tokenizer.chat_template:
        messages = [{"role": "user", "content": "雪 <|return|>"}]
        assert native.apply_chat_template(messages) == tokenizer.apply_chat_template(messages)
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
