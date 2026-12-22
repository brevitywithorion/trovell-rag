"""
trovell/security.py

HTTP-layer security: upload size cap, MIME allowlist, bearer-token
auth, stack-trace redaction. All knobs are env-driven (see
`.env.example`). Fails closed when API_KEY is non-empty: every
endpoint except /health and /visualize requires Bearer auth.

Every setting is read **live** through `trovell.config` rather than
snapshotted at import time. That matters for two reasons:

  - `.env` is loaded into the process environment when `trovell` is
    imported, so a value written there is visible here — but only if we
    read it after that point.
  - `trovell doctor` imports this module to report the operator's
    security posture. When the values were module-level constants
    captured at import, doctor ran in a process that had not loaded
    `.env` yet and therefore reported "API_KEY is empty" for every
    configuration, including ones that had a key.
"""

from __future__ import annotations

import logging
import re
import traceback
from typing import List, Optional, Set

from fastapi import HTTPException, Request, status

from trovell.config import env_bool, env_int, env_str

log = logging.getLogger("ingest.security")


_HTTP_413 = getattr(status, "HTTP_413_CONTENT_TOO_LARGE", 413)


# Live accessors. Each call re-reads the environment, so a value that
# changes after import is picked up without a restart.


def max_upload_bytes() -> int:
    """Upload size cap in bytes. 100 MB default."""
    return env_int("MAX_UPLOAD_BYTES")


def allowed_mime_types() -> Set[str]:
    """The MIME allowlist. Empty = any detected MIME accepted.

    Set to a comma-separated list (`application/pdf,text/markdown`) to
    lock ingestion to a known set.
    """
    raw = env_str("ALLOWED_MIME_TYPES")
    return {m.strip() for m in raw.split(",") if m.strip()}


def api_key() -> str:
    """Bearer-token auth key. Empty = auth disabled."""
    return env_str("API_KEY")


# Routes that stay open even when API_KEY is set. /health for compose
# healthcheck + uptime monitors; /visualize is a static page.
#
# The schema browsers are NOT in the list. With a key set, /docs,
# /openapi.json and /redoc describe the whole API surface — every
# route, every field — to anyone who asks. They are still reachable
# when no key is set, which is the case they are for.
_OPEN_ROUTES = frozenset({"/health", "/visualize"})


def check_content_length(
    content_length_header: Optional[str], limit: Optional[int] = None
) -> None:
    """Reject requests that advertise a body larger than the cap.

    The cap is MAX_UPLOAD_BYTES unless `limit` says otherwise — a
    route may have a tighter one, and the check is only meaningful
    when it uses the cap the route would have applied.

    This reads the header and nothing else. It only protects the disk
    when it is called *before* the body is consumed: Starlette spools
    a multipart body to a temp file while parsing it, so a check that
    runs after the parse is a late notice, not a gate. The upload
    middleware in trovell/main.py calls it before the parse; the
    handlers call it again as a second line of defence.
    """
    if content_length_header is None:
        # No content-length: reject by default unless the operator
        # has set ALLOW_CHUNKED_UPLOADS=1 explicitly. Chunked uploads
        # are a streaming attack surface and the server has no reason
        # to accept them for a normal document-ingestion workflow.
        if not env_bool("ALLOW_CHUNKED_UPLOADS"):
            raise HTTPException(
                status_code=status.HTTP_411_LENGTH_REQUIRED,
                detail="Content-Length header is required for uploads",
            )
        return
    try:
        length = int(content_length_header)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="invalid Content-Length",
        ) from None
    global_limit = max_upload_bytes()
    effective = global_limit if limit is None else min(limit, global_limit)
    if length > effective:
        if effective == global_limit:
            detail = (
                f"upload exceeds MAX_UPLOAD_BYTES={effective} "
                f"(got Content-Length={length})"
            )
        else:
            detail = (
                f"upload exceeds the {effective} byte limit for this endpoint "
                f"(got Content-Length={length})"
            )
        raise HTTPException(
            status_code=_HTTP_413,
            detail=detail,
        )


def check_payload_size(actual_size: int) -> None:
    """Belt-and-suspenders check on the actual byte count after the
    upload is read. Some clients lie about Content-Length."""
    limit = max_upload_bytes()
    if actual_size > limit:
        raise HTTPException(
            status_code=_HTTP_413,
            detail=f"upload exceeds MAX_UPLOAD_BYTES={limit}",
        )


# MIME allowlist


def check_mime(mime: str) -> None:
    """Reject a detected MIME that's outside the allowlist. Empty
    allowlist = accept everything (dev default)."""
    allowed = allowed_mime_types()
    if not allowed:
        return
    if mime not in allowed:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"unsupported mime {mime!r}; "
                f"allowed: {sorted(allowed)}"
            ),
        )


# API key auth


def _unauthorized() -> HTTPException:
    # RFC 7235 wants a WWW-Authenticate header on 401 responses; uvicorn
    # doesn't set one for plain JSONResponses, but including the challenge
    # in the detail keeps well-behaved clients on the right path.
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="missing or invalid Authorization header (expected 'Bearer <API_KEY>')",
        headers={"WWW-Authenticate": "Bearer"},
    )


def _extract_bearer(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization", "")
    if not auth:
        return None
    # Match `Bearer <token>` ignoring case + surrounding whitespace.
    m = re.match(r"^\s*[Bb][Ee][Aa][Rr][Ee][Rr]\s+(.+?)\s*$", auth)
    if not m:
        return None
    return m.group(1).strip()


def require_api_key_if_configured(request: Request) -> None:
    """FastAPI dependency. No-op when API_KEY is empty (dev default).
    Raises 401 when API_KEY is set and the bearer token doesn't match.

    Imported into route signatures as `dependencies=[Depends(require_api_key_if_configured)]`
    or wrapped as middleware (see trovell/main.py). The middleware form is
    used so /health and /visualize stay open without per-route opt-outs.
    """
    expected = api_key()
    if not expected:
        return
    if request.url.path in _OPEN_ROUTES:
        return
    token = _extract_bearer(request)
    if token is None:
        raise _unauthorized()
    # Constant-time-ish compare. secrets.compare_digest handles short
    # tokens correctly; using `!=` would leak length via timing on a
    # network attacker.
    import hmac

    if not hmac.compare_digest(token, expected):
        raise _unauthorized()


# Error-message redaction


def redacted_traceback(exc: BaseException) -> str:
    """Return a traceback string with file paths / line numbers / source
    lines stripped. Use in HTTP responses so a stack trace doesn't leak
    internal layout to callers, but operators can still get the full
    thing from the server log.
    """
    return "".join(
        traceback.format_exception_only(type(exc), exc)
    ).strip()


def log_redacted_traceback(exc: BaseException, where: str) -> None:
    """Server-side: emit the full traceback to the log (so operators
    can debug) but never echo it back to the client."""
    log.error(
        "uncaught exception in %s: %s\n%s",
        where,
        type(exc).__name__,
        "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)),
    )


_JOB_ERROR_MAX_CHARS = 500
# The scheme is capped at 32 characters. With an unbounded ``*`` a long
# run of scheme characters that never reaches "://" is rescanned from
# every position, which is quadratic; real schemes are far shorter.
_URL_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]{0,31}://[^\s'\"<>]+")
# Scheme-less connection details with an unambiguous host shape:
# user@host (optionally with :port), an IPv4 address (optionally with
# :port), or localhost:port. A generic ``name.tld:port`` rule is
# deliberately not used: it also matched source locations such as
# ``universal_parser.py:2730``.
_USERINFO_HOST_RE = re.compile(
    r"(?<![\w.+-])[\w.+-]+(?::[^\s'\"<>@/]*)?@"
    r"(?:localhost|(?:[\w-]+\.)+[A-Za-z]{2,}|(?:\d{1,3}\.){3}\d{1,3}|\[[0-9A-Fa-f:]+\])"
    r"(?::\d{1,5})?(?![\w-])"
)
_IPV4_RE = re.compile(r"(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?::\d{1,5})?(?![\w.])")
_LOCALHOST_PORT_RE = re.compile(r"(?<![\w.-])localhost:\d{1,5}(?![\w.])")
# A bare dotted hostname, optionally with :port, such as the
# ``db.internal`` in "could not connect to db.internal: Connection
# refused". Tokens whose last label is a file extension are left
# alone, so ``universal_parser.py`` and ``report.pdf`` survive; see
# ``_redact_bare_host``.
_BARE_HOST_RE = re.compile(
    r"(?<![\w./@-])(?:[\w-]+\.)+[A-Za-z]{2,}(?::\d{1,5})?(?![\w-])"
)
# Extensions of source, config and document files that show up in
# exception text. A dotted token ending in one of these is read as a
# file name, not a host.
_FILE_EXTENSIONS = frozenset({
    # source and config
    "py", "pyi", "pyc", "js", "mjs", "cjs", "ts", "tsx", "jsx", "java", "kt",
    "go", "rs", "rb", "php", "c", "h", "cpp", "hpp", "cs", "swift", "sh",
    "sql", "json", "yaml", "yml", "toml", "ini", "cfg", "conf", "env", "xml",
    "lock", "log",
    # documents the parser accepts, and archives
    "txt", "md", "rst", "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
    "odt", "rtf", "csv", "tsv", "htm", "html", "eml", "epub",
    "zip", "gz", "tar", "bz2", "xz",
})
# One or more path segments, so single-segment paths such as /data.pdf
# and /uploads are covered as well as /srv/trovell/data/secret.pdf.
_UNIX_PATH_RE = re.compile(r"(?<![\w./-])(?:/[\w.@+-]+)+/?")
_WIN_PATH_RE = re.compile(r"[A-Za-z]:\\(?:[^\s'\"<>\\]+\\)*[^\s'\"<>\\]*")

# The regexes only ever need to see a little more than what can be
# stored: the output is capped at `max_chars`. Scanning a bounded
# prefix keeps a multi-megabyte exception message from being run
# through every pattern in full.
_SCAN_FACTOR = 100
# How far before the cut to look for whitespace. A token that straddles
# the scan cut is only scanned when this much text before the cut holds
# no token boundary; otherwise the cut would split it and could leave a
# partial URL, host or path that no pattern recognises.
_SCAN_BOUNDARY_WINDOW = 1000


def _redact_bare_host(match: re.Match[str]) -> str:
    token = match.group(0)
    host = token.split(":", 1)[0]
    if host.rsplit(".", 1)[-1].lower() in _FILE_EXTENSIONS:
        return token
    return "[redacted-host]"


def _scan_prefix(raw: str, limit: int) -> str:
    """Return at most the first `limit` characters' worth of `raw`,
    cut at whitespace so no token is split."""
    if len(raw) <= limit:
        return raw
    window_start = max(0, limit - _SCAN_BOUNDARY_WINDOW)
    cut = raw.rfind(" ", window_start, limit)
    for sep in ("\t", "\n", "\r"):
        cut = max(cut, raw.rfind(sep, window_start, limit))
    if cut >= window_start:
        return raw[:cut]
    return raw[:limit]


def sanitize_job_error(exc: BaseException | str, max_chars: int = _JOB_ERROR_MAX_CHARS) -> str:
    """Return a redacted, length-capped summary suitable for storing on a
    failed job row and serving over the API.

    Strips URLs, scheme-less hosts and logins (``10.0.0.5:5432``,
    ``admin@db.internal``, ``db.internal``, ``localhost:6333``) and
    filesystem paths, and caps the length at `max_chars` (default 500).
    File names and source locations (``universal_parser.py:2730``) are
    kept.

    Accepts an exception or an already formatted message string. An
    exception is rendered as ``ExcType: message``, the same format the
    worker stores; a string is sanitized as it is, so re-sanitizing a
    stored value (as ``JobStore.update`` does) never adds a second
    prefix. Sanitizing is idempotent. Only a bounded prefix of the
    input is scanned. Callers should log the full exception
    server-side.
    """
    if isinstance(exc, str):
        raw = exc
    else:
        message = str(exc)
        name = type(exc).__name__
        raw = f"{name}: {message}" if message else name
    # A negative cap is meaningless here; treat it as zero.
    max_chars = max(max_chars, 0)
    raw = _scan_prefix(raw, max(max_chars, 1) * _SCAN_FACTOR)
    cleaned = _URL_RE.sub("[redacted-url]", raw)
    cleaned = _USERINFO_HOST_RE.sub("[redacted-host]", cleaned)
    cleaned = _IPV4_RE.sub("[redacted-host]", cleaned)
    cleaned = _LOCALHOST_PORT_RE.sub("[redacted-host]", cleaned)
    cleaned = _BARE_HOST_RE.sub(_redact_bare_host, cleaned)
    cleaned = _WIN_PATH_RE.sub("[redacted-path]", cleaned)
    cleaned = _UNIX_PATH_RE.sub("[redacted-path]", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) <= max_chars:
        return cleaned
    if max_chars <= 3:
        return cleaned[:max_chars]
    return cleaned[: max_chars - 3].rstrip() + "..."


# Path traversal
# -------------
#
# There is no path-traversal guard here, and there is not one in the
# codebase at all. The one that used to be here (`safe_resolve`) was
# never called: the HTTP API takes uploads, not paths, and the CLI
# runs as the operator and may legitimately be pointed anywhere on
# their own disk. Confining the CLI to the working directory would
# break `trovell ingest ~/Documents/papers`, and a guard that is never
# applied protects nothing. The traversal risk that *was* real — the
# CLI's file walk following a symlinked directory out of the tree it
# was pointed at — is fixed where it belongs, in the walk itself
# (`trovell/cli.py::_walk_files`).


# Diagnostics


def diagnostics() -> List[str]:
    """Return human-readable notes for `trovell doctor`. Helps the
    operator spot a permissive security posture before deploying."""
    notes: List[str] = []
    if not api_key():
        notes.append(
            "API_KEY is empty — every endpoint is open. Set API_KEY in .env for any non-dev deploy.",
        )
    if not allowed_mime_types():
        notes.append(
            "ALLOWED_MIME_TYPES is empty — any MIME the detector returns is accepted. "
            "Set this for hostile upload surfaces.",
        )
    limit = max_upload_bytes()
    if limit > 500 * 1024 * 1024:
        notes.append(
            f"MAX_UPLOAD_BYTES={limit} is > 500 MB — make sure your reverse proxy "
            "is also limiting requests, or a single client can OOM the server.",
        )
    return notes