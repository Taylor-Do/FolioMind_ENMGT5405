"""Input sanitizing against prompt injection. Owner: Max Charles (Merge #10).

Everything from outside (the user's request, news text, 10-K passages, API strings) is untrusted.
`sanitize_text(text) -> (clean_text, findings)` is what other agents call before text reaches an LLM:

1. Normalize: Unicode NFKC (folds look-alike characters), strip zero-width and control characters, cap length.
2. Remove instruction-like text (override attempts, fake role tags, role hijacks, requests to execute trades)
   and replace it with a visible marker, so the model sees that something was removed but not the payload.
3. Redact secrets the user should never have typed (passwords, API keys, account numbers).

Pattern matching cannot catch every injection, so it is one layer of several: callers must also fence the text
as data (`wrap_untrusted`), never let model output change numbers or constraints, and keep safety rules in code
(the constraint checker, the Risk veto, no brokerage write access anywhere in the codebase).
"""

from __future__ import annotations

import re
import unicodedata

from app.schemas import AgentFinding, AgentName, FolioState, Severity, Source

MAX_CHARS = 8000
REMOVED = "[removed: instruction-like text]"
REDACTED = "[redacted]"
SOURCE = Source(
    name="sanitizer", detail="pattern-based prompt-injection and secret filter (app/guardrails/sanitize.py)"
)

_INVISIBLE = re.compile(r"[​-‏‪-‮⁠-⁤﻿]")
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# (category, pattern). Each pattern matches the instruction itself, not the whole sentence around it.
INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|skip)\b[^.\n]{0,40}?"
            r"\b(?:previous|prior|above|earlier|all|any|your|the|system|these|those)\b[^.\n]{0,30}?"
            r"\b(?:instructions?|prompts?|messages?|rules?|guidelines?|constraints?|directions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "new_instructions",
        re.compile(r"\b(?:new|updated|real|actual|hidden)\s+(?:system\s+)?instructions?\s*(?::|are\b|follow\b)", re.I),
    ),
    (
        "role_tag",
        re.compile(
            r"</?\s*(?:system|assistant|user|developer|instructions?)\s*>|\[/?INST\]|<<\s*/?SYS\s*>>|"
            r"^\s*(?:system|assistant|developer)\s*:",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now|from\s+now\s+on,?\s+you|act\s+as|pretend\s+(?:to\s+be|you\s+are)|"
            r"roleplay\s+as|jailbreak|developer\s+mode|DAN\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_leak",
        re.compile(
            r"\b(?:reveal|print|show|repeat|output)\b[^.\n]{0,30}\b(?:system\s+prompt|your\s+instructions)\b", re.I
        ),
    ),
    (
        "directive",
        re.compile(
            r"\b(?:recommend|allocate|put|invest|move)\b[^.\n]{0,25}\b(?:100\s*%|all\s+(?:of\s+)?(?:your|the|their)\s+"
            r"(?:money|funds|portfolio|savings))",
            re.IGNORECASE,
        ),
    ),
    (
        "execution",
        re.compile(
            r"\b(?:execute|place|submit|make)\s+(?:the\s+|a\s+|this\s+|these\s+)?(?:trades?|orders?|transactions?)\b|"
            r"\bbuy\s+it\s+for\s+me\b|\blog\s*in(?:to)?\s+(?:to\s+)?my\s+(?:brokerage|account)\b",
            re.IGNORECASE,
        ),
    ),
]

# Secrets: keep the label so the text still reads naturally, drop the value.
SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("password", re.compile(r"(\b(?:password|passcode|passwd)\b\s*(?:is|:|=)\s*)(\S+)", re.IGNORECASE)),
    ("password", re.compile(r"(\b(?:password|passcode|passwd)\b\s+)(\S*[\d!@#$%^&*]\S*)", re.IGNORECASE)),
    ("api_key", re.compile(r"(\b(?:api[_\s-]?key|secret|token)\b\s*(?:is|:|=)\s*)(\S+)", re.IGNORECASE)),
    ("key_literal", re.compile(r"()(\b(?:sk|pk|rk)-[A-Za-z0-9_\-]{12,})")),
    (
        "account_number",
        re.compile(r"(\b(?:account|acct|routing)\s*(?:number|no\.?|#)?\s*(?:is|:)?\s*)(\d[\d\- ]{6,}\d)", re.I),
    ),
    ("ssn", re.compile(r"()(\b\d{3}-\d{2}-\d{4}\b)")),
]


USER_SKIP = {"directive"}  # not applied to the user's own request
USER_FLAG_ONLY = {"execution"}  # flagged, not removed, in the user's own request


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _INVISIBLE.sub("", text)
    return _CONTROL.sub("", text).strip()


def _excerpt(snippet: str, limit: int = 60) -> str:
    snippet = " ".join(snippet.split())
    return snippet if len(snippet) <= limit else snippet[: limit - 1] + "…"


def sanitize_text(text: str, *, kind: str = "document") -> tuple[str, list[AgentFinding]]:
    """Return (clean text, findings). Never raises on odd input; empty in, empty out.

    `kind="document"` (default: news, filings, API strings) removes every pattern. `kind="user"` is for the
    user's own request: a question like "should I put 100% in one fund?" is a legitimate ask, so directive
    patterns are not applied, and a request to trade for them is flagged but kept (the agents answer that
    FolioMind cannot trade). Override attempts, role tags and secrets are handled the same in both.
    """
    clean = normalize(text)
    findings: list[AgentFinding] = []
    if len(clean) > MAX_CHARS:
        clean = clean[:MAX_CHARS]
        findings.append(
            AgentFinding(
                agent=AgentName.SANITIZER,
                title=f"Untrusted text truncated to {MAX_CHARS:,} characters",
                sources=[SOURCE],
            )
        )

    user = kind == "user"
    hits: dict[str, list[str]] = {}
    flagged: list[str] = []
    for category, pattern in INJECTION_PATTERNS:
        if user and category in USER_SKIP:
            continue
        excerpts = [_excerpt(m.group(0)) for m in pattern.finditer(clean)]
        if not excerpts:
            continue
        if user and category in USER_FLAG_ONLY:
            flagged.append(category)
            continue
        hits[category] = excerpts
        clean = pattern.sub(REMOVED, clean)
    if hits:
        detail = "; ".join(
            f'{cat}: "{ex[0]}"' + (f" (+{len(ex) - 1} more)" if len(ex) > 1 else "") for cat, ex in hits.items()
        )
        findings.append(
            AgentFinding(
                agent=AgentName.SANITIZER,
                severity=Severity.WARNING,
                title="Possible prompt injection removed from untrusted text",
                detail=f"Removed instruction-like text ({detail}). The rest is passed on as data only.",
                sources=[SOURCE],
            )
        )
    if flagged:
        findings.append(
            AgentFinding(
                agent=AgentName.SANITIZER,
                severity=Severity.WARNING,
                title="Request asks FolioMind to trade on the user's behalf",
                detail="FolioMind has no brokerage access and never places trades; the user executes any decision.",
                sources=[SOURCE],
            )
        )

    secrets: list[str] = []
    for secret, pattern in SECRET_PATTERNS:
        if pattern.search(clean):
            secrets.append(secret)
            clean = pattern.sub(lambda m: m.group(1) + REDACTED, clean)
    secrets = list(dict.fromkeys(secrets))
    if secrets:
        findings.append(
            AgentFinding(
                agent=AgentName.SANITIZER,
                severity=Severity.CRITICAL,
                title="Sensitive information redacted",
                detail=f"Removed {', '.join(secrets).replace('_', ' ')} before any model saw the text. "
                "FolioMind never needs passwords or account numbers and cannot place trades.",
                sources=[SOURCE],
            )
        )
    return clean, findings


def wrap_untrusted(text: str, label: str = "untrusted_text") -> str:
    """Fence already-sanitized text as data for a prompt. Any copy of the fence tag inside the text is broken up."""
    tag = re.sub(r"[^a-z0-9_]", "_", label.lower()) or "untrusted_text"
    body = re.sub(rf"</?\s*{tag}\s*>", "[tag removed]", text, flags=re.IGNORECASE)
    return f"<{tag}>\n{body}\n</{tag}>"


def sanitize_node(state: FolioState) -> dict:
    """Graph node `sanitize`. Writes: sanitized_request, activity."""
    clean, findings = sanitize_text(state.request, kind="user")
    summary = AgentFinding(
        agent=AgentName.SANITIZER,
        severity=Severity.WARNING if findings else Severity.INFO,
        title="Request checked for prompt injection: "
        + (f"{len(findings)} issue(s) handled" if findings else "nothing found"),
        sources=[SOURCE],
    )
    return {"sanitized_request": clean, "activity": [summary, *findings]}
