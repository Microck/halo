"""Harvest real open-license public technical specifications via Firecrawl v2 API.

Saves full provenance receipts (URL, license, HTTP status, SHA-256, extracted section
headings, and Firecrawl metadata) to `ft_meta/corpus/spec_sources.json` and raw
Markdown extracts to the local scratch cache (never redistributed in git).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SPEC_MANIFEST: list[dict[str, str]] = [
    # --- TRAIN (8 spec families) ---
    {
        "family_id": "rfc9110_http_semantics",
        "split": "train",
        "title": "RFC 9110: HTTP Semantics",
        "url": "https://datatracker.ietf.org/doc/html/rfc9110",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc9111_http_caching",
        "split": "train",
        "title": "RFC 9111: HTTP Caching",
        "url": "https://datatracker.ietf.org/doc/html/rfc9111",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc6749_7636_oauth_pkce",
        "split": "train",
        "title": "RFC 7636: Proof Key for Code Exchange by OAuth Public Clients",
        "url": "https://datatracker.ietf.org/doc/html/rfc7636",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc7519_8725_jwt",
        "split": "train",
        "title": "RFC 8725: JSON Web Token Best Current Practices",
        "url": "https://datatracker.ietf.org/doc/html/rfc8725",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc8446_tls13",
        "split": "train",
        "title": "RFC 8446: The Transport Layer Security (TLS) Protocol Version 1.3",
        "url": "https://datatracker.ietf.org/doc/html/rfc8446",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc6265_cookies",
        "split": "train",
        "title": "RFC 6265: HTTP State Management Mechanism",
        "url": "https://datatracker.ietf.org/doc/html/rfc6265",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc9457_problem_details",
        "split": "train",
        "title": "RFC 9457: Problem Details for HTTP APIs",
        "url": "https://datatracker.ietf.org/doc/html/rfc9457",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc7515_jws",
        "split": "train",
        "title": "RFC 7515: JSON Web Signature (JWS)",
        "url": "https://datatracker.ietf.org/doc/html/rfc7515",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    # --- DEV (2 completely disjoint spec families) ---
    {
        "family_id": "rfc6797_hsts",
        "split": "dev",
        "title": "RFC 6797: HTTP Strict Transport Security (HSTS)",
        "url": "https://datatracker.ietf.org/doc/html/rfc6797",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc7662_7009_oauth_tokens",
        "split": "dev",
        "title": "RFC 7662: OAuth 2.0 Token Introspection",
        "url": "https://datatracker.ietf.org/doc/html/rfc7662",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    # --- HELD-OUT TEST (3 completely disjoint spec families) ---
    {
        "family_id": "rfc9113_http2",
        "split": "test",
        "title": "RFC 9113: HTTP/2",
        "url": "https://datatracker.ietf.org/doc/html/rfc9113",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc8555_acme",
        "split": "test",
        "title": "RFC 8555: Automatic Certificate Management Environment (ACME)",
        "url": "https://datatracker.ietf.org/doc/html/rfc8555",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "w3c_fetch_cors",
        "split": "test",
        "title": "W3C Recommendation / WHATWG Fetch CORS Protocol (MDN/W3C CORS Reference)",
        "url": "https://www.w3.org/TR/cors/",
        "license": "W3C Software and Document License",
        "license_url": "https://www.w3.org/Consortium/Legal/2015/copyright-software-and-document",
        "publisher": "W3C",
    },
    # --- FRESH ORGANIZER-TESTABLE FAMILIES (3 completely disjoint spec families) ---
    {
        "family_id": "w3c_csp3",
        "split": "fresh",
        "title": "W3C Content Security Policy Level 3",
        "url": "https://www.w3.org/TR/CSP3/",
        "license": "W3C Software and Document License",
        "license_url": "https://www.w3.org/Consortium/Legal/2015/copyright-software-and-document",
        "publisher": "W3C",
    },
    {
        "family_id": "rfc8484_doh",
        "split": "fresh",
        "title": "RFC 8484: DNS Queries over HTTPS (DoH)",
        "url": "https://datatracker.ietf.org/doc/html/rfc8484",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
    {
        "family_id": "rfc9421_http_signatures",
        "split": "fresh",
        "title": "RFC 9421: HTTP Message Signatures",
        "url": "https://datatracker.ietf.org/doc/html/rfc9421",
        "license": "IETF Trust Legal Provisions (TLP 5.0 / BSD-3-Clause code components)",
        "license_url": "https://trustee.ietf.org/documents/trust-legal-provisions/",
        "publisher": "IETF",
    },
]


def load_env_key(env_file: str, key: str) -> str:
    if os.environ.get(key):
        return os.environ[key]
    p = Path(env_file)
    if p.is_file():
        for line in p.read_text(errors="ignore").splitlines():
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            if k.replace("export ", "").strip() == key:
                return v.strip().strip('"').strip("'")
    raise RuntimeError(f"Missing {key} in env or {env_file}")


def firecrawl_scrape(api_key: str, url: str, max_retries: int = 4) -> dict[str, Any]:
    payload = json.dumps({
        "url": url,
        "formats": ["markdown"],
        "onlyMainContent": True,
        "timeout": 45000,
    }).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            "https://api.firecrawl.dev/v2/scrape",
            data=payload,
            method="POST",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt + 1 < max_retries:
                wait_s = 15 * (attempt + 1)
                print(f"    429 rate limit on {url}; waiting {wait_s}s ...", flush=True)
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Exhausted retries for {url}")


def firecrawl_credit_usage(api_key: str) -> dict[str, Any]:
    req = urllib.request.Request(
        "https://api.firecrawl.dev/v2/team/credit-usage",
        headers={"Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


def extract_normative_summary(markdown: str) -> dict[str, Any]:
    headings = []
    for line in markdown.splitlines():
        m = re.match(r"^(#{1,4})\s+(.+?)\s*$", line)
        if m:
            h = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", m.group(2)).strip()
            if h and len(h) <= 120:
                headings.append(h)
    must_count = len(re.findall(r"\bMUST(?:\s+NOT)?\b", markdown))
    should_count = len(re.findall(r"\bSHOULD(?:\s+NOT)?\b", markdown))
    may_count = len(re.findall(r"\bMAY\b", markdown))
    return {
        "char_count": len(markdown),
        "line_count": len(markdown.splitlines()),
        "must_normative_count": must_count,
        "should_normative_count": should_count,
        "may_normative_count": may_count,
        "sample_headings": headings[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-file", default="/home/ubuntu/halo-competition/.env")
    ap.add_argument("--raw-dir", default="/home/ubuntu/halo-scratch/sprint/ft-meta/firecrawl_raw")
    ap.add_argument(
        "--ledger-out",
        default="/home/ubuntu/halo-worktrees/sprint-ft-meta/ft_meta/corpus/spec_sources.json",
    )
    args = ap.parse_args()

    api_key = load_env_key(args.env_file, "FIRECRAWL_API_KEY")
    raw_dir = Path(args.raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = Path(args.ledger_out)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)

    before_credits = firecrawl_credit_usage(api_key).get("data", {}).get("remainingCredits")
    records = []

    for spec in SPEC_MANIFEST:
        fid = spec["family_id"]
        raw_md_path = raw_dir / f"{fid}.md"
        meta_cache_path = raw_dir / f"{fid}.meta.json"
        if raw_md_path.is_file() and raw_md_path.stat().st_size >= 1000:
            md = raw_md_path.read_text(encoding="utf-8")
            cached = json.loads(meta_cache_path.read_text(encoding="utf-8")) if meta_cache_path.is_file() else {}
            sha256 = hashlib.sha256(md.encode("utf-8")).hexdigest()
            summary = extract_normative_summary(md)
            rec = {
                "family_id": fid,
                "split": spec["split"],
                "title": spec["title"],
                "url": spec["url"],
                "source_url_resolved": cached.get("source_url_resolved", spec["url"]),
                "http_status": cached.get("http_status", 200),
                "publisher": spec["publisher"],
                "license": spec["license"],
                "license_url": spec["license_url"],
                "scraped_at_utc": cached.get("scraped_at_utc", datetime.now(timezone.utc).isoformat()),
                "scrape_seconds": cached.get("scrape_seconds", 0.0),
                "firecrawl_scrape_id": cached.get("firecrawl_scrape_id"),
                "markdown_sha256": sha256,
                "normative_stats": summary,
            }
            records.append(rec)
            print(f"  CACHED {fid}: {summary['char_count']} chars, sha256={sha256[:12]}", flush=True)
            continue

        t0 = time.time()
        print(f"Scraping {fid} ({spec['url']}) ...", flush=True)
        resp = firecrawl_scrape(api_key, spec["url"])
        elapsed = round(time.time() - t0, 2)
        if not resp.get("success"):
            raise RuntimeError(f"Firecrawl failed for {fid}: {resp}")
        data = resp.get("data", {})
        md = data.get("markdown", "")
        meta = data.get("metadata", {})
        if len(md) < 1000:
            raise RuntimeError(f"Suspiciously short scrape for {fid}: {len(md)} chars")
        raw_md_path.write_text(md, encoding="utf-8")
        sha256 = hashlib.sha256(md.encode("utf-8")).hexdigest()
        summary = extract_normative_summary(md)
        rec = {
            "family_id": fid,
            "split": spec["split"],
            "title": spec["title"],
            "url": spec["url"],
            "source_url_resolved": meta.get("sourceURL", spec["url"]),
            "http_status": meta.get("statusCode", 200),
            "publisher": spec["publisher"],
            "license": spec["license"],
            "license_url": spec["license_url"],
            "scraped_at_utc": datetime.now(timezone.utc).isoformat(),
            "scrape_seconds": elapsed,
            "firecrawl_scrape_id": meta.get("scrapeId") or data.get("scrapeId"),
            "markdown_sha256": sha256,
            "normative_stats": summary,
        }
        meta_cache_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        records.append(rec)
        print(
            f"  OK {fid}: {summary['char_count']} chars, "
            f"MUST={summary['must_normative_count']}, SHOULD={summary['should_normative_count']}, "
            f"sha256={sha256[:12]} ({elapsed}s)",
            flush=True,
        )
        time.sleep(7.0)

    after_credits = firecrawl_credit_usage(api_key).get("data", {}).get("remainingCredits")
    credits_used = (before_credits - after_credits) if (before_credits is not None and after_credits is not None) else len(records)

    ledger = {
        "harvest_tool": "firecrawl-v2-scrape",
        "harvested_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_specs": len(records),
        "credits_used_this_run": credits_used,
        "split_counts": {
            s: sum(1 for r in records if r["split"] == s)
            for s in ("train", "dev", "test", "fresh")
        },
        "specs": records,
    }
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Saved {len(records)} real spec receipts to {ledger_path}. Firecrawl credits used: {credits_used}")


if __name__ == "__main__":
    main()
