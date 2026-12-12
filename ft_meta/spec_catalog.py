"""16 real-world technical specification families grounded in Firecrawl-harvested RFCs & W3C specs.

Strictly partitioned by ENTIRE specification family across splits:
- train (8 families): RFC 9110, RFC 9111, RFC 7636, RFC 8725, RFC 8446, RFC 6265, RFC 9457, RFC 7515
- dev   (2 families): RFC 6797 (HSTS), RFC 7662 (OAuth Introspection)
- test  (3 families): RFC 9113 (HTTP/2), RFC 8555 (ACME), W3C Fetch/CORS
- fresh (3 families): W3C CSP Level 3, RFC 8484 (DoH), RFC 9421 (HTTP Message Signatures)

Every family uses completely disjoint JSON Pointer config paths and real RFC/W3C section IDs.
"""

from __future__ import annotations

import json
from typing import Any


def _render_constraint_prose(constraint: dict[str, Any]) -> str:
    """Render a machine-executable constraint into unambiguous technical specification text."""
    op = constraint["op"]
    if op == "eq":
        return f"`{constraint['path']}` MUST equal `{json.dumps(constraint['value'])}`."
    if op == "neq":
        return f"`{constraint['path']}` MUST NOT equal `{json.dumps(constraint['value'])}`."
    if op == "gte":
        return f"`{constraint['path']}` MUST be an integer >= `{constraint['value']}`."
    if op == "lte":
        return f"`{constraint['path']}` MUST be an integer <= `{constraint['value']}`."
    if op == "between":
        lo, hi = constraint["value"]
        return f"`{constraint['path']}` MUST be an integer between `{lo}` and `{hi}` inclusive."
    if op == "in_set":
        return f"`{constraint['path']}` MUST be one of `{json.dumps(constraint['value'])}`."
    if op == "not_in_set":
        return f"`{constraint['path']}` MUST NOT be in `{json.dumps(constraint['value'])}`."
    if op == "contains":
        return f"List `{constraint['path']}` MUST include `{json.dumps(constraint['value'])}`."
    if op == "excludes":
        return f"List `{constraint['path']}` MUST NOT include `{json.dumps(constraint['value'])}`."
    if op == "rel_lte":
        return f"Cross-field invariant: `{constraint['left_path']}` MUST be <= `{constraint['right_path']}`."
    if op == "linear_lte":
        mult = int(constraint.get("mult", 1))
        offset = int(constraint.get("offset", 0))
        lhs = f"`{mult} * {constraint['left_path']}`" if mult != 1 else f"`{constraint['left_path']}`"
        if offset > 0:
            lhs = f"{lhs} + `{offset}`"
        elif offset < 0:
            lhs = f"{lhs} - `{abs(offset)}`"
        return f"Arithmetic invariant: {lhs} MUST be <= `{constraint['right_path']}`."
    if op.startswith("cond_"):
        sub = op[len("cond_"):]
        sub_text = _render_constraint_prose({
            "op": sub,
            "path": constraint["then_path"],
            "value": constraint["then_value"],
        })
        return f"Conditional requirement: if `{constraint['if_path']}` == `{json.dumps(constraint['if_value'])}`, then {sub_text}"
    raise ValueError(f"Unsupported op: {op}")


SPEC_FAMILIES: dict[str, dict[str, Any]] = {
    # =========================================================================
    # TRAIN FAMILIES (8)
    # =========================================================================
    "rfc9110_http_semantics": {
        "split": "train",
        "spec_code": "RFC-9110",
        "title": "RFC 9110: HTTP Semantics",
        "schema": {
            "/http/require_host_header": {"type": "bool"},
            "/http/max_header_bytes": {"type": "int", "min": 1024, "max": 65536},
            "/http/max_uri_bytes": {"type": "int", "min": 512, "max": 32768},
            "/http/allowed_methods": {"type": "list", "values": ["GET", "HEAD", "POST", "PUT", "DELETE", "OPTIONS", "TRACE"]},
            "/http/content_negotiation": {"type": "enum", "values": ["strict", "lenient", "disabled"]},
            "/http/expect_continue_mode": {"type": "enum", "values": ["rfc9110", "ignore", "reject"]},
            "/http/retry_after_cap_sec": {"type": "int", "min": 10, "max": 3600},
        },
        "groups": [
            {
                "group": "host_validation",
                "section": "S7.2",
                "variants": [
                    {"op": "eq", "path": "/http/require_host_header", "value": True},
                    {"op": "eq", "path": "/http/require_host_header", "value": False},
                ],
            },
            {
                "group": "header_limit",
                "section": "S15.5.31",
                "variants": [
                    {"op": "lte", "path": "/http/max_header_bytes", "value": 8192},
                    {"op": "between", "path": "/http/max_header_bytes", "value": [4096, 16384]},
                    {"op": "gte", "path": "/http/max_header_bytes", "value": 16384},
                ],
            },
            {
                "group": "method_safety",
                "section": "S9.3.8",
                "variants": [
                    {"op": "excludes", "path": "/http/allowed_methods", "value": "TRACE"},
                    {"op": "contains", "path": "/http/allowed_methods", "value": "HEAD"},
                    {"op": "excludes", "path": "/http/allowed_methods", "value": "DELETE"},
                ],
            },
            {
                "group": "negotiation_expect",
                "section": "S10.1.1",
                "variants": [
                    {"op": "cond_eq", "if_path": "/http/content_negotiation", "if_value": "strict", "then_path": "/http/expect_continue_mode", "then_value": "rfc9110"},
                    {"op": "in_set", "path": "/http/content_negotiation", "value": ["strict", "lenient"]},
                ],
            },
            {
                "group": "uri_vs_header_bound",
                "section": "S15.5.15",
                "variants": [
                    {"op": "rel_lte", "left_path": "/http/max_uri_bytes", "right_path": "/http/max_header_bytes"},
                ],
            },
        ],
    },
    "rfc9111_http_caching": {
        "split": "train",
        "spec_code": "RFC-9111",
        "title": "RFC 9111: HTTP Caching",
        "schema": {
            "/cache/max_age_sec": {"type": "int", "min": 0, "max": 86400},
            "/cache/s_maxage_sec": {"type": "int", "min": 0, "max": 86400},
            "/cache/stale_while_revalidate_sec": {"type": "int", "min": 0, "max": 86400},
            "/cache/visibility": {"type": "enum", "values": ["public", "private", "no-store"]},
            "/cache/directives": {"type": "list", "values": ["must-revalidate", "no-transform", "immutable", "no-cache", "proxy-revalidate"]},
            "/cache/vary_accept_encoding": {"type": "bool"},
            "/cache/allow_auth_shared_cache": {"type": "bool"},
        },
        "groups": [
            {
                "group": "cache_ttl",
                "section": "S5.2.2.1",
                "variants": [
                    {"op": "lte", "path": "/cache/max_age_sec", "value": 600},
                    {"op": "between", "path": "/cache/max_age_sec", "value": [60, 3600]},
                    {"op": "gte", "path": "/cache/max_age_sec", "value": 1800},
                ],
            },
            {
                "group": "cache_visibility",
                "section": "S5.2.2.7",
                "variants": [
                    {"op": "eq", "path": "/cache/visibility", "value": "private"},
                    {"op": "in_set", "path": "/cache/visibility", "value": ["private", "no-store"]},
                    {"op": "eq", "path": "/cache/visibility", "value": "public"},
                ],
            },
            {
                "group": "revalidation_directives",
                "section": "S5.2.2.2",
                "variants": [
                    {"op": "contains", "path": "/cache/directives", "value": "must-revalidate"},
                    {"op": "excludes", "path": "/cache/directives", "value": "immutable"},
                    {"op": "contains", "path": "/cache/directives", "value": "no-transform"},
                ],
            },
            {
                "group": "auth_shared_guard",
                "section": "S3.5",
                "variants": [
                    {"op": "cond_eq", "if_path": "/cache/visibility", "if_value": "public", "then_path": "/cache/allow_auth_shared_cache", "then_value": False},
                    {"op": "eq", "path": "/cache/vary_accept_encoding", "value": True},
                ],
            },
            {
                "group": "stale_bound",
                "section": "S4.2.4",
                "variants": [
                    {"op": "rel_lte", "left_path": "/cache/stale_while_revalidate_sec", "right_path": "/cache/max_age_sec"},
                ],
            },
        ],
    },
    "rfc6749_7636_oauth_pkce": {
        "split": "train",
        "spec_code": "RFC-7636",
        "title": "RFC 7636: OAuth 2.0 PKCE",
        "schema": {
            "/pkce/client_type": {"type": "enum", "values": ["public", "confidential"]},
            "/pkce/challenge_method": {"type": "enum", "values": ["S256", "plain", "none"]},
            "/pkce/verifier_min_len": {"type": "int", "min": 32, "max": 128},
            "/pkce/verifier_max_len": {"type": "int", "min": 32, "max": 128},
            "/pkce/allowed_grants": {"type": "list", "values": ["authorization_code", "refresh_token", "implicit", "password", "client_credentials"]},
            "/pkce/exact_redirect_match": {"type": "bool"},
            "/pkce/auth_code_ttl_sec": {"type": "int", "min": 30, "max": 900},
        },
        "groups": [
            {
                "group": "pkce_method",
                "section": "S4.2",
                "variants": [
                    {"op": "eq", "path": "/pkce/challenge_method", "value": "S256"},
                    {"op": "in_set", "path": "/pkce/challenge_method", "value": ["S256", "plain"]},
                    {"op": "neq", "path": "/pkce/challenge_method", "value": "none"},
                ],
            },
            {
                "group": "grant_policy",
                "section": "S4.3",
                "variants": [
                    {"op": "excludes", "path": "/pkce/allowed_grants", "value": "implicit"},
                    {"op": "excludes", "path": "/pkce/allowed_grants", "value": "password"},
                    {"op": "contains", "path": "/pkce/allowed_grants", "value": "authorization_code"},
                ],
            },
            {
                "group": "code_lifetime",
                "section": "S4.4",
                "variants": [
                    {"op": "lte", "path": "/pkce/auth_code_ttl_sec", "value": 120},
                    {"op": "between", "path": "/pkce/auth_code_ttl_sec", "value": [60, 300]},
                    {"op": "gte", "path": "/pkce/auth_code_ttl_sec", "value": 300},
                ],
            },
            {
                "group": "public_client_pkce",
                "section": "S4.1",
                "variants": [
                    {"op": "cond_eq", "if_path": "/pkce/client_type", "if_value": "public", "then_path": "/pkce/challenge_method", "then_value": "S256"},
                    {"op": "eq", "path": "/pkce/exact_redirect_match", "value": True},
                ],
            },
            {
                "group": "verifier_len_order",
                "section": "S4.1.1",
                "variants": [
                    {"op": "rel_lte", "left_path": "/pkce/verifier_min_len", "right_path": "/pkce/verifier_max_len"},
                ],
            },
        ],
    },
    "rfc7519_8725_jwt": {
        "split": "train",
        "spec_code": "RFC-8725",
        "title": "RFC 8725: JWT Best Current Practices",
        "schema": {
            "/jwt/allowed_algs": {"type": "list", "values": ["RS256", "ES256", "EdDSA", "HS256", "none"]},
            "/jwt/require_explicit_typ": {"type": "bool"},
            "/jwt/clock_skew_sec": {"type": "int", "min": 0, "max": 600},
            "/jwt/max_token_ttl_sec": {"type": "int", "min": 60, "max": 86400},
            "/jwt/audience_validation": {"type": "enum", "values": ["strict", "prefix", "disabled"]},
            "/jwt/allow_nested_jwt": {"type": "bool"},
            "/jwt/issuer_pinning": {"type": "bool"},
        },
        "groups": [
            {
                "group": "alg_safety",
                "section": "S3.1",
                "variants": [
                    {"op": "excludes", "path": "/jwt/allowed_algs", "value": "none"},
                    {"op": "contains", "path": "/jwt/allowed_algs", "value": "ES256"},
                    {"op": "excludes", "path": "/jwt/allowed_algs", "value": "HS256"},
                ],
            },
            {
                "group": "typ_validation",
                "section": "S3.11",
                "variants": [
                    {"op": "eq", "path": "/jwt/require_explicit_typ", "value": True},
                    {"op": "eq", "path": "/jwt/require_explicit_typ", "value": False},
                ],
            },
            {
                "group": "token_ttl",
                "section": "S3.8",
                "variants": [
                    {"op": "lte", "path": "/jwt/max_token_ttl_sec", "value": 900},
                    {"op": "between", "path": "/jwt/max_token_ttl_sec", "value": [300, 3600]},
                    {"op": "gte", "path": "/jwt/max_token_ttl_sec", "value": 3600},
                ],
            },
            {
                "group": "aud_iss_coupling",
                "section": "S3.9",
                "variants": [
                    {"op": "cond_eq", "if_path": "/jwt/audience_validation", "if_value": "strict", "then_path": "/jwt/issuer_pinning", "then_value": True},
                    {"op": "eq", "path": "/jwt/audience_validation", "value": "strict"},
                ],
            },
            {
                "group": "skew_within_ttl",
                "section": "S3.7",
                "variants": [
                    {"op": "rel_lte", "left_path": "/jwt/clock_skew_sec", "right_path": "/jwt/max_token_ttl_sec"},
                ],
            },
        ],
    },
    "rfc8446_tls13": {
        "split": "train",
        "spec_code": "RFC-8446",
        "title": "RFC 8446: TLS 1.3",
        "schema": {
            "/tls/min_version": {"type": "enum", "values": ["1.0", "1.1", "1.2", "1.3"]},
            "/tls/ciphers": {"type": "list", "values": ["TLS_AES_256_GCM_SHA384", "TLS_AES_128_GCM_SHA256", "TLS_CHACHA20_POLY1305_SHA256", "TLS_RSA_WITH_AES_128_CBC_SHA"]},
            "/tls/allow_0rtt_early_data": {"type": "bool"},
            "/tls/anti_replay_enabled": {"type": "bool"},
            "/tls/ticket_lifetime_sec": {"type": "int", "min": 60, "max": 604800},
            "/tls/key_rotation_sec": {"type": "int", "min": 60, "max": 604800},
            "/tls/require_sni": {"type": "bool"},
        },
        "groups": [
            {
                "group": "tls_version",
                "section": "S4.2.1",
                "variants": [
                    {"op": "eq", "path": "/tls/min_version", "value": "1.3"},
                    {"op": "in_set", "path": "/tls/min_version", "value": ["1.2", "1.3"]},
                    {"op": "eq", "path": "/tls/min_version", "value": "1.2"},
                ],
            },
            {
                "group": "cipher_hygiene",
                "section": "S9.1",
                "variants": [
                    {"op": "excludes", "path": "/tls/ciphers", "value": "TLS_RSA_WITH_AES_128_CBC_SHA"},
                    {"op": "contains", "path": "/tls/ciphers", "value": "TLS_AES_128_GCM_SHA256"},
                    {"op": "contains", "path": "/tls/ciphers", "value": "TLS_AES_256_GCM_SHA384"},
                ],
            },
            {
                "group": "ticket_ttl",
                "section": "S4.6.1",
                "variants": [
                    {"op": "lte", "path": "/tls/ticket_lifetime_sec", "value": 86400},
                    {"op": "between", "path": "/tls/ticket_lifetime_sec", "value": [3600, 172800]},
                    {"op": "gte", "path": "/tls/ticket_lifetime_sec", "value": 172800},
                ],
            },
            {
                "group": "early_data_replay",
                "section": "S8.1",
                "variants": [
                    {"op": "cond_eq", "if_path": "/tls/allow_0rtt_early_data", "if_value": True, "then_path": "/tls/anti_replay_enabled", "then_value": True},
                    {"op": "eq", "path": "/tls/allow_0rtt_early_data", "value": False},
                ],
            },
            {
                "group": "ticket_vs_rotation",
                "section": "S4.6.2",
                "variants": [
                    {"op": "rel_lte", "left_path": "/tls/ticket_lifetime_sec", "right_path": "/tls/key_rotation_sec"},
                ],
            },
        ],
    },
    "rfc6265_cookies": {
        "split": "train",
        "spec_code": "RFC-6265",
        "title": "RFC 6265: HTTP State Management (Cookies)",
        "schema": {
            "/cookie/name_prefix": {"type": "enum", "values": ["__Host-", "__Secure-", "none"]},
            "/cookie/secure_flag": {"type": "bool"},
            "/cookie/http_only": {"type": "bool"},
            "/cookie/same_site": {"type": "enum", "values": ["Strict", "Lax", "None"]},
            "/cookie/max_age_sec": {"type": "int", "min": 60, "max": 31536000},
            "/cookie/idle_timeout_sec": {"type": "int", "min": 60, "max": 31536000},
            "/cookie/domain_attr_present": {"type": "bool"},
        },
        "groups": [
            {
                "group": "cookie_secure",
                "section": "S4.1.2.5",
                "variants": [
                    {"op": "eq", "path": "/cookie/secure_flag", "value": True},
                    {"op": "eq", "path": "/cookie/http_only", "value": True},
                    {"op": "eq", "path": "/cookie/secure_flag", "value": False},
                ],
            },
            {
                "group": "samesite_policy",
                "section": "S4.1.2.7",
                "variants": [
                    {"op": "eq", "path": "/cookie/same_site", "value": "Strict"},
                    {"op": "in_set", "path": "/cookie/same_site", "value": ["Strict", "Lax"]},
                    {"op": "eq", "path": "/cookie/same_site", "value": "None"},
                ],
            },
            {
                "group": "cookie_lifetime",
                "section": "S4.1.2.2",
                "variants": [
                    {"op": "lte", "path": "/cookie/max_age_sec", "value": 86400},
                    {"op": "between", "path": "/cookie/max_age_sec", "value": [1800, 604800]},
                    {"op": "gte", "path": "/cookie/max_age_sec", "value": 604800},
                ],
            },
            {
                "group": "host_prefix_coupling",
                "section": "S4.1.3",
                "variants": [
                    {"op": "cond_eq", "if_path": "/cookie/name_prefix", "if_value": "__Host-", "then_path": "/cookie/domain_attr_present", "then_value": False},
                    {"op": "cond_eq", "if_path": "/cookie/same_site", "if_value": "None", "then_path": "/cookie/secure_flag", "then_value": True},
                ],
            },
            {
                "group": "idle_vs_max_age",
                "section": "S5.3",
                "variants": [
                    {"op": "rel_lte", "left_path": "/cookie/idle_timeout_sec", "right_path": "/cookie/max_age_sec"},
                ],
            },
        ],
    },
    "rfc9457_problem_details": {
        "split": "train",
        "spec_code": "RFC-9457",
        "title": "RFC 9457: Problem Details for HTTP APIs",
        "schema": {
            "/problem/media_type": {"type": "enum", "values": ["application/problem+json", "application/json", "text/plain"]},
            "/problem/default_type_uri": {"type": "enum", "values": ["about:blank", "https://api.example/probs/err", "relative"]},
            "/problem/include_status_member": {"type": "bool"},
            "/problem/expose_stack_trace": {"type": "bool"},
            "/problem/max_detail_chars": {"type": "int", "min": 64, "max": 4096},
            "/problem/max_title_chars": {"type": "int", "min": 16, "max": 1024},
            "/problem/extension_fields": {"type": "list", "values": ["errors", "trace_id", "sql_query", "retry_after"]},
        },
        "groups": [
            {
                "group": "problem_media",
                "section": "S3.1",
                "variants": [
                    {"op": "eq", "path": "/problem/media_type", "value": "application/problem+json"},
                    {"op": "in_set", "path": "/problem/media_type", "value": ["application/problem+json", "application/json"]},
                    {"op": "eq", "path": "/problem/media_type", "value": "application/json"},
                ],
            },
            {
                "group": "problem_leakage",
                "section": "S5",
                "variants": [
                    {"op": "excludes", "path": "/problem/extension_fields", "value": "sql_query"},
                    {"op": "contains", "path": "/problem/extension_fields", "value": "trace_id"},
                    {"op": "eq", "path": "/problem/expose_stack_trace", "value": False},
                ],
            },
            {
                "group": "detail_length",
                "section": "S3.1.4",
                "variants": [
                    {"op": "lte", "path": "/problem/max_detail_chars", "value": 512},
                    {"op": "between", "path": "/problem/max_detail_chars", "value": [128, 1024]},
                    {"op": "gte", "path": "/problem/max_detail_chars", "value": 1024},
                ],
            },
            {
                "group": "blank_type_status",
                "section": "S4.2.1",
                "variants": [
                    {"op": "cond_eq", "if_path": "/problem/default_type_uri", "if_value": "about:blank", "then_path": "/problem/include_status_member", "then_value": True},
                    {"op": "eq", "path": "/problem/include_status_member", "value": True},
                ],
            },
            {
                "group": "title_vs_detail",
                "section": "S3.1.3",
                "variants": [
                    {"op": "rel_lte", "left_path": "/problem/max_title_chars", "right_path": "/problem/max_detail_chars"},
                ],
            },
        ],
    },
    "rfc7515_jws": {
        "split": "train",
        "spec_code": "RFC-7515",
        "title": "RFC 7515: JSON Web Signature (JWS)",
        "schema": {
            "/jws/serialization": {"type": "enum", "values": ["compact", "json_general", "json_flattened"]},
            "/jws/reject_unknown_crit": {"type": "bool"},
            "/jws/allow_unencoded_b64": {"type": "bool"},
            "/jws/allowed_headers": {"type": "list", "values": ["alg", "kid", "typ", "crit", "jku", "x5u"]},
            "/jws/min_rsa_bits": {"type": "int", "min": 1024, "max": 4096},
            "/jws/max_rsa_bits": {"type": "int", "min": 1024, "max": 4096},
            "/jws/require_kid": {"type": "bool"},
        },
        "groups": [
            {
                "group": "crit_enforcement",
                "section": "S4.1.11",
                "variants": [
                    {"op": "eq", "path": "/jws/reject_unknown_crit", "value": True},
                    {"op": "eq", "path": "/jws/reject_unknown_crit", "value": False},
                ],
            },
            {
                "group": "remote_key_headers",
                "section": "S4.1.2",
                "variants": [
                    {"op": "excludes", "path": "/jws/allowed_headers", "value": "jku"},
                    {"op": "excludes", "path": "/jws/allowed_headers", "value": "x5u"},
                    {"op": "contains", "path": "/jws/allowed_headers", "value": "kid"},
                ],
            },
            {
                "group": "rsa_strength",
                "section": "S10.2",
                "variants": [
                    {"op": "gte", "path": "/jws/min_rsa_bits", "value": 2048},
                    {"op": "gte", "path": "/jws/min_rsa_bits", "value": 3072},
                    {"op": "lte", "path": "/jws/min_rsa_bits", "value": 2048},
                ],
            },
            {
                "group": "b64_crit_coupling",
                "section": "S4.1.11.b64",
                "variants": [
                    {"op": "cond_contains", "if_path": "/jws/allow_unencoded_b64", "if_value": True, "then_path": "/jws/allowed_headers", "then_value": "crit"},
                    {"op": "eq", "path": "/jws/require_kid", "value": True},
                ],
            },
            {
                "group": "rsa_bounds",
                "section": "S10.2.1",
                "variants": [
                    {"op": "rel_lte", "left_path": "/jws/min_rsa_bits", "right_path": "/jws/max_rsa_bits"},
                ],
            },
        ],
    },
    # =========================================================================
    # DEV FAMILIES (2 — NEVER IN TRAIN)
    # =========================================================================
    "rfc6797_hsts": {
        "split": "dev",
        "spec_code": "RFC-6797",
        "title": "RFC 6797: HTTP Strict Transport Security (HSTS)",
        "schema": {
            "/hsts/max_age_sec": {"type": "int", "min": 0, "max": 63072000},
            "/hsts/min_preload_age_sec": {"type": "int", "min": 0, "max": 63072000},
            "/hsts/include_subdomains": {"type": "bool"},
            "/hsts/preload_directive": {"type": "bool"},
            "/hsts/send_over_http": {"type": "bool"},
            "/hsts/redirect_status": {"type": "enum", "values": ["301", "308", "302", "none"]},
            "/hsts/directives": {"type": "list", "values": ["max-age", "includeSubDomains", "preload", "report-uri"]},
        },
        "groups": [
            {
                "group": "hsts_max_age",
                "section": "S6.1.1",
                "variants": [
                    {"op": "gte", "path": "/hsts/max_age_sec", "value": 31536000},
                    {"op": "between", "path": "/hsts/max_age_sec", "value": [10886400, 31536000]},
                    {"op": "lte", "path": "/hsts/max_age_sec", "value": 86400},
                ],
            },
            {
                "group": "hsts_transport",
                "section": "S7.2",
                "variants": [
                    {"op": "eq", "path": "/hsts/send_over_http", "value": False},
                    {"op": "eq", "path": "/hsts/send_over_http", "value": True},
                ],
            },
            {
                "group": "hsts_redirect",
                "section": "S7.2.1",
                "variants": [
                    {"op": "in_set", "path": "/hsts/redirect_status", "value": ["301", "308"]},
                    {"op": "eq", "path": "/hsts/redirect_status", "value": "308"},
                    {"op": "neq", "path": "/hsts/redirect_status", "value": "none"},
                ],
            },
            {
                "group": "preload_subdomains",
                "section": "S6.1.2",
                "variants": [
                    {"op": "cond_eq", "if_path": "/hsts/preload_directive", "if_value": True, "then_path": "/hsts/include_subdomains", "then_value": True},
                    {"op": "contains", "path": "/hsts/directives", "value": "includeSubDomains"},
                ],
            },
            {
                "group": "preload_age_order",
                "section": "S6.1.3",
                "variants": [
                    {"op": "rel_lte", "left_path": "/hsts/min_preload_age_sec", "right_path": "/hsts/max_age_sec"},
                ],
            },
        ],
    },
    "rfc7662_7009_oauth_tokens": {
        "split": "dev",
        "spec_code": "RFC-7662",
        "title": "RFC 7662: OAuth 2.0 Token Introspection",
        "schema": {
            "/introspect/endpoint_auth": {"type": "enum", "values": ["client_secret_basic", "private_key_jwt", "mtls", "none"]},
            "/introspect/require_tls": {"type": "bool"},
            "/introspect/expose_inactive_claims": {"type": "bool"},
            "/introspect/cache_response_sec": {"type": "int", "min": 0, "max": 3600},
            "/introspect/token_ttl_sec": {"type": "int", "min": 60, "max": 7200},
            "/introspect/supported_hints": {"type": "list", "values": ["access_token", "refresh_token", "id_token"]},
            "/introspect/rate_limit_rpm": {"type": "int", "min": 10, "max": 10000},
        },
        "groups": [
            {
                "group": "introspect_auth",
                "section": "S2.1",
                "variants": [
                    {"op": "in_set", "path": "/introspect/endpoint_auth", "value": ["private_key_jwt", "mtls"]},
                    {"op": "neq", "path": "/introspect/endpoint_auth", "value": "none"},
                    {"op": "eq", "path": "/introspect/endpoint_auth", "value": "client_secret_basic"},
                ],
            },
            {
                "group": "inactive_claim_hygiene",
                "section": "S2.2",
                "variants": [
                    {"op": "eq", "path": "/introspect/expose_inactive_claims", "value": False},
                    {"op": "eq", "path": "/introspect/expose_inactive_claims", "value": True},
                ],
            },
            {
                "group": "hint_policy",
                "section": "S2.1.1",
                "variants": [
                    {"op": "contains", "path": "/introspect/supported_hints", "value": "access_token"},
                    {"op": "excludes", "path": "/introspect/supported_hints", "value": "id_token"},
                    {"op": "contains", "path": "/introspect/supported_hints", "value": "refresh_token"},
                ],
            },
            {
                "group": "auth_tls_coupling",
                "section": "S4",
                "variants": [
                    {"op": "cond_eq", "if_path": "/introspect/endpoint_auth", "if_value": "client_secret_basic", "then_path": "/introspect/require_tls", "then_value": True},
                    {"op": "eq", "path": "/introspect/require_tls", "value": True},
                ],
            },
            {
                "group": "cache_within_token_ttl",
                "section": "S4.1",
                "variants": [
                    {"op": "rel_lte", "left_path": "/introspect/cache_response_sec", "right_path": "/introspect/token_ttl_sec"},
                ],
            },
        ],
    },
    # =========================================================================
    # HELD-OUT TEST FAMILIES (3 — NEVER IN TRAIN OR DEV)
    # =========================================================================
    "rfc9113_http2": {
        "split": "test",
        "spec_code": "RFC-9113",
        "title": "RFC 9113: HTTP/2",
        "schema": {
            "/h2/max_frame_size": {"type": "int", "min": 16384, "max": 16777215},
            "/h2/max_concurrent_streams": {"type": "int", "min": 1, "max": 10000},
            "/h2/initial_window_size": {"type": "int", "min": 1024, "max": 1048576},
            "/h2/max_window_size": {"type": "int", "min": 1024, "max": 1048576},
            "/h2/enable_server_push": {"type": "bool"},
            "/h2/tls_mode": {"type": "enum", "values": ["tls13_only", "tls12_modern", "cleartext_h2c"]},
            "/h2/alpn_list": {"type": "list", "values": ["h2", "http/1.1", "spdy/3.1"]},
        },
        "groups": [
            {
                "group": "h2_frame_limit",
                "section": "S6.5.2",
                "variants": [
                    {"op": "between", "path": "/h2/max_frame_size", "value": [16384, 65536]},
                    {"op": "gte", "path": "/h2/max_frame_size", "value": 32768},
                    {"op": "lte", "path": "/h2/max_frame_size", "value": 16384},
                ],
            },
            {
                "group": "h2_streams",
                "section": "S5.1.2",
                "variants": [
                    {"op": "gte", "path": "/h2/max_concurrent_streams", "value": 100},
                    {"op": "between", "path": "/h2/max_concurrent_streams", "value": [100, 500]},
                    {"op": "lte", "path": "/h2/max_concurrent_streams", "value": 50},
                ],
            },
            {
                "group": "h2_alpn",
                "section": "S3.3",
                "variants": [
                    {"op": "excludes", "path": "/h2/alpn_list", "value": "spdy/3.1"},
                    {"op": "contains", "path": "/h2/alpn_list", "value": "h2"},
                    {"op": "eq", "path": "/h2/enable_server_push", "value": False},
                ],
            },
            {
                "group": "h2_tls_alpn_coupling",
                "section": "S9.2",
                "variants": [
                    {"op": "cond_contains", "if_path": "/h2/tls_mode", "if_value": "tls13_only", "then_path": "/h2/alpn_list", "then_value": "h2"},
                    {"op": "in_set", "path": "/h2/tls_mode", "value": ["tls13_only", "tls12_modern"]},
                ],
            },
            {
                "group": "h2_window_order",
                "section": "S6.9.2",
                "variants": [
                    {"op": "rel_lte", "left_path": "/h2/initial_window_size", "right_path": "/h2/max_window_size"},
                ],
            },
        ],
    },
    "rfc8555_acme": {
        "split": "test",
        "spec_code": "RFC-8555",
        "title": "RFC 8555: ACME Certificate Management",
        "schema": {
            "/acme/require_https": {"type": "bool"},
            "/acme/auth_header_mode": {"type": "enum", "values": ["kid_only", "jwk_only", "both_kid_and_jwk"]},
            "/acme/post_as_get_enabled": {"type": "bool"},
            "/acme/allowed_challenges": {"type": "list", "values": ["http-01", "dns-01", "tls-alpn-01", "tls-sni-01"]},
            "/acme/nonce_ttl_sec": {"type": "int", "min": 30, "max": 86400},
            "/acme/order_expiry_sec": {"type": "int", "min": 60, "max": 604800},
            "/acme/enforce_replay_nonce": {"type": "bool"},
        },
        "groups": [
            {
                "group": "acme_transport",
                "section": "S6.1",
                "variants": [
                    {"op": "eq", "path": "/acme/require_https", "value": True},
                    {"op": "eq", "path": "/acme/post_as_get_enabled", "value": True},
                    {"op": "eq", "path": "/acme/require_https", "value": False},
                ],
            },
            {
                "group": "acme_jws_exclusivity",
                "section": "S6.2",
                "variants": [
                    {"op": "neq", "path": "/acme/auth_header_mode", "value": "both_kid_and_jwk"},
                    {"op": "eq", "path": "/acme/auth_header_mode", "value": "kid_only"},
                    {"op": "eq", "path": "/acme/auth_header_mode", "value": "jwk_only"},
                ],
            },
            {
                "group": "acme_challenges",
                "section": "S8",
                "variants": [
                    {"op": "excludes", "path": "/acme/allowed_challenges", "value": "tls-sni-01"},
                    {"op": "contains", "path": "/acme/allowed_challenges", "value": "dns-01"},
                    {"op": "contains", "path": "/acme/allowed_challenges", "value": "http-01"},
                ],
            },
            {
                "group": "acme_replay_coupling",
                "section": "S6.5",
                "variants": [
                    {"op": "cond_eq", "if_path": "/acme/post_as_get_enabled", "if_value": True, "then_path": "/acme/enforce_replay_nonce", "then_value": True},
                    {"op": "eq", "path": "/acme/enforce_replay_nonce", "value": True},
                ],
            },
            {
                "group": "acme_nonce_vs_order",
                "section": "S6.5.1",
                "variants": [
                    {"op": "rel_lte", "left_path": "/acme/nonce_ttl_sec", "right_path": "/acme/order_expiry_sec"},
                ],
            },
        ],
    },
    "w3c_fetch_cors": {
        "split": "test",
        "spec_code": "W3C-CORS",
        "title": "W3C Fetch / Cross-Origin Resource Sharing (CORS)",
        "schema": {
            "/cors/allow_origin": {"type": "enum", "values": ["*", "https://app.example", "https://admin.example", "null"]},
            "/cors/allow_credentials": {"type": "bool"},
            "/cors/preflight_max_age_sec": {"type": "int", "min": 0, "max": 86400},
            "/cors/session_ttl_sec": {"type": "int", "min": 60, "max": 86400},
            "/cors/allow_methods": {"type": "list", "values": ["GET", "POST", "PUT", "DELETE", "PATCH", "TRACE"]},
            "/cors/vary_origin_header": {"type": "bool"},
            "/cors/private_network_access": {"type": "bool"},
        },
        "groups": [
            {
                "group": "cors_origin_policy",
                "section": "S5.1",
                "variants": [
                    {"op": "in_set", "path": "/cors/allow_origin", "value": ["https://app.example", "https://admin.example"]},
                    {"op": "neq", "path": "/cors/allow_origin", "value": "null"},
                    {"op": "eq", "path": "/cors/allow_origin", "value": "*"},
                ],
            },
            {
                "group": "cors_preflight_age",
                "section": "S5.5",
                "variants": [
                    {"op": "lte", "path": "/cors/preflight_max_age_sec", "value": 600},
                    {"op": "between", "path": "/cors/preflight_max_age_sec", "value": [300, 7200]},
                    {"op": "gte", "path": "/cors/preflight_max_age_sec", "value": 3600},
                ],
            },
            {
                "group": "cors_methods",
                "section": "S5.6",
                "variants": [
                    {"op": "excludes", "path": "/cors/allow_methods", "value": "TRACE"},
                    {"op": "contains", "path": "/cors/allow_methods", "value": "GET"},
                    {"op": "excludes", "path": "/cors/allow_methods", "value": "DELETE"},
                ],
            },
            {
                "group": "cors_wildcard_credentials",
                "section": "S5.2",
                "variants": [
                    {"op": "cond_neq", "if_path": "/cors/allow_credentials", "if_value": True, "then_path": "/cors/allow_origin", "then_value": "*"},
                    {"op": "eq", "path": "/cors/vary_origin_header", "value": True},
                ],
            },
            {
                "group": "cors_preflight_vs_session",
                "section": "S6.2",
                "variants": [
                    {"op": "rel_lte", "left_path": "/cors/preflight_max_age_sec", "right_path": "/cors/session_ttl_sec"},
                ],
            },
        ],
    },
    # =========================================================================
    # FRESH ORGANIZER-TESTABLE FAMILIES (3 — NEVER IN TRAIN, DEV, OR TEST)
    # =========================================================================
    "w3c_csp3": {
        "split": "fresh",
        "spec_code": "W3C-CSP3",
        "title": "W3C Content Security Policy Level 3",
        "schema": {
            "/csp/default_src": {"type": "enum", "values": ["'none'", "'self'", "https:", "*"]},
            "/csp/script_sources": {"type": "list", "values": ["'self'", "'strict-dynamic'", "'unsafe-inline'", "'unsafe-eval'", "https://cdn.example"]},
            "/csp/object_src": {"type": "enum", "values": ["'none'", "'self'", "*"]},
            "/csp/frame_ancestors": {"type": "enum", "values": ["'none'", "'self'", "https://portal.example", "*"]},
            "/csp/enforcement_mode": {"type": "enum", "values": ["enforce", "report-only"]},
            "/csp/report_endpoint_configured": {"type": "bool"},
            "/csp/nonce_min_bits": {"type": "int", "min": 32, "max": 512},
            "/csp/nonce_max_bits": {"type": "int", "min": 32, "max": 512},
        },
        "groups": [
            {
                "group": "csp_script_safety",
                "section": "S6.1",
                "variants": [
                    {"op": "excludes", "path": "/csp/script_sources", "value": "'unsafe-inline'"},
                    {"op": "excludes", "path": "/csp/script_sources", "value": "'unsafe-eval'"},
                    {"op": "contains", "path": "/csp/script_sources", "value": "'strict-dynamic'"},
                ],
            },
            {
                "group": "csp_object_frame",
                "section": "S6.1.12",
                "variants": [
                    {"op": "eq", "path": "/csp/object_src", "value": "'none'"},
                    {"op": "in_set", "path": "/csp/frame_ancestors", "value": ["'none'", "'self'"]},
                    {"op": "eq", "path": "/csp/object_src", "value": "'self'"},
                ],
            },
            {
                "group": "csp_default_fallback",
                "section": "S6.1.3",
                "variants": [
                    {"op": "in_set", "path": "/csp/default_src", "value": ["'none'", "'self'"]},
                    {"op": "eq", "path": "/csp/default_src", "value": "'none'"},
                    {"op": "eq", "path": "/csp/default_src", "value": "https:"},
                ],
            },
            {
                "group": "csp_report_coupling",
                "section": "S3.2",
                "variants": [
                    {"op": "cond_eq", "if_path": "/csp/enforcement_mode", "if_value": "report-only", "then_path": "/csp/report_endpoint_configured", "then_value": True},
                    {"op": "eq", "path": "/csp/enforcement_mode", "value": "enforce"},
                ],
            },
            {
                "group": "csp_nonce_bounds",
                "section": "S2.3.1",
                "variants": [
                    {"op": "rel_lte", "left_path": "/csp/nonce_min_bits", "right_path": "/csp/nonce_max_bits"},
                ],
            },
        ],
    },
    "rfc8484_doh": {
        "split": "fresh",
        "spec_code": "RFC-8484",
        "title": "RFC 8484: DNS Queries over HTTPS (DoH)",
        "schema": {
            "/doh/media_type": {"type": "enum", "values": ["application/dns-message", "application/dns-json", "application/octet-stream"]},
            "/doh/allowed_methods": {"type": "list", "values": ["GET", "POST", "PUT", "DELETE"]},
            "/doh/get_base64url_nopad": {"type": "bool"},
            "/doh/https_only": {"type": "bool"},
            "/doh/http_cache_ttl_sec": {"type": "int", "min": 0, "max": 86400},
            "/doh/dns_min_record_ttl_sec": {"type": "int", "min": 0, "max": 86400},
            "/doh/max_payload_bytes": {"type": "int", "min": 512, "max": 65535},
        },
        "groups": [
            {
                "group": "doh_media",
                "section": "S4.1",
                "variants": [
                    {"op": "eq", "path": "/doh/media_type", "value": "application/dns-message"},
                    {"op": "in_set", "path": "/doh/media_type", "value": ["application/dns-message", "application/dns-json"]},
                    {"op": "eq", "path": "/doh/media_type", "value": "application/dns-json"},
                ],
            },
            {
                "group": "doh_methods",
                "section": "S4.1.1",
                "variants": [
                    {"op": "contains", "path": "/doh/allowed_methods", "value": "POST"},
                    {"op": "excludes", "path": "/doh/allowed_methods", "value": "PUT"},
                    {"op": "contains", "path": "/doh/allowed_methods", "value": "GET"},
                ],
            },
            {
                "group": "doh_payload_cap",
                "section": "S6",
                "variants": [
                    {"op": "between", "path": "/doh/max_payload_bytes", "value": [512, 4096]},
                    {"op": "lte", "path": "/doh/max_payload_bytes", "value": 4096},
                    {"op": "gte", "path": "/doh/max_payload_bytes", "value": 8192},
                ],
            },
            {
                "group": "doh_get_encoding_coupling",
                "section": "S4.1.2",
                "variants": [
                    {"op": "cond_eq", "if_path": "/doh/https_only", "if_value": True, "then_path": "/doh/get_base64url_nopad", "then_value": True},
                    {"op": "eq", "path": "/doh/https_only", "value": True},
                ],
            },
            {
                "group": "doh_cache_vs_dns_ttl",
                "section": "S5.1",
                "variants": [
                    {"op": "rel_lte", "left_path": "/doh/http_cache_ttl_sec", "right_path": "/doh/dns_min_record_ttl_sec"},
                ],
            },
        ],
    },
    "rfc9421_http_signatures": {
        "split": "fresh",
        "spec_code": "RFC-9421",
        "title": "RFC 9421: HTTP Message Signatures",
        "schema": {
            "/httpsig/signature_alg": {"type": "enum", "values": ["ed25519", "ecdsa-p256-sha256", "rsa-pss-sha512", "hmac-sha256", "rsa-v1_5-sha256"]},
            "/httpsig/covered_components": {"type": "list", "values": ["@method", "@target-uri", "@authority", "content-digest", "date"]},
            "/httpsig/require_created_param": {"type": "bool"},
            "/httpsig/require_expires_param": {"type": "bool"},
            "/httpsig/clock_leeway_sec": {"type": "int", "min": 0, "max": 900},
            "/httpsig/signature_window_sec": {"type": "int", "min": 30, "max": 3600},
            "/httpsig/keyid_required": {"type": "bool"},
        },
        "groups": [
            {
                "group": "httpsig_alg",
                "section": "S3.3",
                "variants": [
                    {"op": "in_set", "path": "/httpsig/signature_alg", "value": ["ed25519", "ecdsa-p256-sha256", "rsa-pss-sha512"]},
                    {"op": "eq", "path": "/httpsig/signature_alg", "value": "ed25519"},
                    {"op": "neq", "path": "/httpsig/signature_alg", "value": "rsa-v1_5-sha256"},
                ],
            },
            {
                "group": "httpsig_components",
                "section": "S2.2",
                "variants": [
                    {"op": "contains", "path": "/httpsig/covered_components", "value": "@authority"},
                    {"op": "contains", "path": "/httpsig/covered_components", "value": "content-digest"},
                    {"op": "contains", "path": "/httpsig/covered_components", "value": "@method"},
                ],
            },
            {
                "group": "httpsig_window",
                "section": "S2.3",
                "variants": [
                    {"op": "lte", "path": "/httpsig/signature_window_sec", "value": 300},
                    {"op": "between", "path": "/httpsig/signature_window_sec", "value": [60, 600]},
                    {"op": "gte", "path": "/httpsig/signature_window_sec", "value": 600},
                ],
            },
            {
                "group": "httpsig_expires_coupling",
                "section": "S2.3.1",
                "variants": [
                    {"op": "cond_eq", "if_path": "/httpsig/require_expires_param", "if_value": True, "then_path": "/httpsig/require_created_param", "then_value": True},
                    {"op": "eq", "path": "/httpsig/keyid_required", "value": True},
                ],
            },
            {
                "group": "httpsig_leeway_vs_window",
                "section": "S3.2",
                "variants": [
                    {"op": "rel_lte", "left_path": "/httpsig/clock_leeway_sec", "right_path": "/httpsig/signature_window_sec"},
                ],
            },
        ],
    },
}


def families_for_split(split: str) -> list[str]:
    return [fid for fid, spec in SPEC_FAMILIES.items() if spec["split"] == split]


def verify_zero_schema_overlap() -> dict[str, Any]:
    """Assert every split has completely disjoint spec families and JSON Pointer paths."""
    by_split: dict[str, set[str]] = {"train": set(), "dev": set(), "test": set(), "fresh": set()}
    for fid, spec in SPEC_FAMILIES.items():
        by_split[spec["split"]].update(spec["schema"].keys())
    overlaps = {}
    splits = list(by_split.keys())
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            inter = sorted(by_split[a] & by_split[b])
            if inter:
                overlaps[f"{a}_vs_{b}"] = inter
    if overlaps:
        raise AssertionError(f"Schema path overlap across splits: {overlaps}")
    return {k: len(v) for k, v in by_split.items()}
