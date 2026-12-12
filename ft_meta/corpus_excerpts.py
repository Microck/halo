"""Extract clean, bounded normative RFC/W3C context sections from Firecrawl-scraped Markdown.

Stores concise, license-attributed technical excerpts (capped per spec) into
`ft_meta/corpus/spec_excerpts.json` so every SpecPatch v3 prompt embeds authentic
normative specification text from the Firecrawl harvest without redistributing
complete raw web pages.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def clean_markdown_excerpt(md: str, target_chars: int = 10000) -> list[dict[str, str]]:
    """Extract 4 clean, high-signal normative paragraphs/sections (~2.5k chars each) from scraped MD."""
    # Strip markdown links [text](url) -> text and excessive blank lines
    text = re.sub(r"\[([^\]]{1,120})\]\([^)]+\)", r"\1", md)
    text = re.sub(r"[ \t]+", " ", text)
    lines = [ln.strip() for ln in text.splitlines()]

    # Filter out boilerplate header / TOC / copyright noise and collect substantive paragraphs
    paragraphs: list[str] = []
    buf: list[str] = []
    for ln in lines:
        if not ln:
            if buf:
                p = " ".join(buf).strip()
                if len(p) >= 120 and not any(
                    bad in p.lower()
                    for bad in (
                        "table of contents",
                        "status of this memo",
                        "copyright notice",
                        "internet engineering task force",
                        "rfc editor",
                        "acknowledgements",
                        "normative references",
                        "informative references",
                        "author's address",
                        "w3c liability",
                    )
                ):
                    paragraphs.append(p)
                buf = []
        else:
            # Skip pure separator lines or bare page footers
            if re.fullmatch(r"[-=*_#\. ]{3,}", ln) or ln.startswith("[Page "):
                continue
            buf.append(ln)
    if buf:
        p = " ".join(buf).strip()
        if len(p) >= 120:
            paragraphs.append(p)

    # Prioritize paragraphs containing normative RFC 2119 keywords (MUST / SHOULD / REQUIRED / SHALL)
    normative = [p for p in paragraphs if re.search(r"\b(MUST|SHOULD|REQUIRED|SHALL|RECOMMENDED)\b", p)]
    pool = normative if len(normative) >= 8 else paragraphs

    # Spread selection evenly across the document into 4 distinct blocks
    chunks: list[dict[str, str]] = []
    per_block = target_chars // 4
    if not pool:
        return [{"block_id": "EXCERPT-1", "text": text[:target_chars]}]

    step = max(1, len(pool) // 4)
    for b_idx in range(4):
        start = min(b_idx * step, max(0, len(pool) - 1))
        acc: list[str] = []
        total = 0
        for p in pool[start:]:
            if total + len(p) > per_block and acc:
                break
            acc.append(p[:900])
            total += min(len(p), 900)
        chunks.append({
            "block_id": f"SPEC-EXCERPT-{b_idx + 1}",
            "text": "\n\n".join(acc),
        })
    return chunks


def main() -> None:
    import argparse

    corpus_dir = Path(__file__).resolve().parent / "corpus"
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="data/firecrawl_raw")
    ap.add_argument("--ledger-path", default=str(corpus_dir / "spec_sources.json"))
    ap.add_argument("--out-path", default=str(corpus_dir / "spec_excerpts.json"))
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    ledger_path = Path(args.ledger_path)
    out_path = Path(args.out_path)

    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    excerpts: dict[str, Any] = {}
    total_chars = 0
    for rec in ledger["specs"]:
        fid = rec["family_id"]
        md = (raw_dir / f"{fid}.md").read_text(encoding="utf-8")
        blocks = clean_markdown_excerpt(md, target_chars=9600)
        excerpts[fid] = {
            "title": rec["title"],
            "url": rec["url"],
            "license": rec["license"],
            "markdown_sha256": rec["markdown_sha256"],
            "blocks": blocks,
        }
        chars = sum(len(b["text"]) for b in blocks)
        total_chars += chars
        print(f"  {fid:28s}: {len(blocks)} blocks, {chars} chars")

    out_path.write_text(json.dumps(excerpts, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {len(excerpts)} Firecrawl spec excerpts ({total_chars / 1024:.1f} KiB) to {out_path}")


if __name__ == "__main__":
    main()
