"""
GitHub helpers: diff download, source-file download, hash utilities.

Implements the two key rules from the pgsql skill:
  1. Check local PGSQL_SLA_TRIAGING/ for a pre-existing REL_*_to_REL_*.diff before fetching.
  2. Prefer tag-based diffs (REL_17_1...REL_17_2) over commit-hash diffs.
"""
import hashlib
import re
import shutil  # NEW-GH-A: module-level import, not inside a conditional block
import ssl
import time
from pathlib import Path
from typing import Optional

import httpx

GITHUB_RAW = "https://raw.githubusercontent.com"
GITHUB_API = "https://api.github.com"

# Transient network failures (TLS handshake timeout, connection reset, dropped
# connection) — the same class of error offline/llm/api_client.py already retries for
# the hosted-LLM API path. raw.githubusercontent.com / api.github.com occasionally fail
# a single request under a flaky network or an intercepting TLS proxy; a bare retry a
# few seconds later usually succeeds. Non-transient errors (DNS failure, invalid URL,
# HTTP status errors) are NOT in this set and propagate immediately, unchanged.
_RETRYABLE_NETWORK_ERRORS = (
    httpx.TimeoutException, httpx.ConnectError, httpx.ReadError, httpx.RemoteProtocolError,
)
_MAX_NETWORK_RETRIES = 3


def _get_with_retry(client: httpx.Client, url: str, headers: dict, label: str) -> httpx.Response:
    """client.get() with bounded retry + capped exponential backoff on a transient
    network error. Raises on the final attempt so the caller's existing
    except httpx.RequestError handling (TimeoutException/ConnectError/etc. are all
    RequestError subclasses) is unchanged."""
    for attempt in range(_MAX_NETWORK_RETRIES + 1):
        try:
            return client.get(url, headers=headers)
        except _RETRYABLE_NETWORK_ERRORS as e:
            if attempt == _MAX_NETWORK_RETRIES:
                raise
            delay = min(2 ** attempt, 8)
            print(f"  [retry] {label}: {type(e).__name__} — "
                  f"retry {attempt + 1}/{_MAX_NETWORK_RETRIES} in {delay}s…")
            time.sleep(delay)


# GH-TLS: httpx verifies against the bundled certifi store, which does NOT include
# corporate TLS-interception CAs. On Windows those CAs live in the OS ROOT/CA store,
# so we build the SSL context from the system store instead of certifi. This lets the
# per-file fetch from raw.githubusercontent.com succeed behind an intercepting proxy
# without disabling verification. ssl.create_default_context() calls load_default_certs()
# which, on Windows, enumerates the OS certificate stores.
_SSL_CONTEXT: Optional[ssl.SSLContext] = None


def _ssl_context() -> ssl.SSLContext:
    global _SSL_CONTEXT
    if _SSL_CONTEXT is None:
        _SSL_CONTEXT = ssl.create_default_context()
    return _SSL_CONTEXT


def _headers(pat: Optional[str] = None) -> dict:
    h = {"Accept": "application/vnd.github.v3+json"}
    if pat:
        # GH-7: use Bearer scheme (preferred since 2021; 'token' is deprecated)
        h["Authorization"] = f"Bearer {pat}"
    return h


# ---------------------------------------------------------------------------
# Tag existence check
# ---------------------------------------------------------------------------

def check_tag_exists(repo: str, tag: str, pat: Optional[str] = None) -> bool:
    url = f"{GITHUB_API}/repos/{repo}/git/ref/tags/{tag}"
    try:
        with httpx.Client(timeout=15, verify=_ssl_context()) as client:
            resp = client.get(url, headers=_headers(pat))
            return resp.status_code == 200
    except httpx.RequestError:
        return False


def _decrement_last_int(tag: str) -> Optional[str]:
    """
    Return `tag` with its final integer run decremented by one, or None if it has no
    integer or that integer is already 0.

    Engine-agnostic: works for every release-tag shape the project uses —
    'r9.0.7' -> 'r9.0.6', 'mysql-8.0.36' -> 'mysql-8.0.35', 'REL_17_2' -> 'REL_17_1'.
    """
    m = None
    for m in re.finditer(r"\d+", tag):
        pass  # keep the LAST match
    if m is None:
        return None
    n = int(m.group())
    if n <= 0:
        return None
    return tag[:m.start()] + str(n - 1) + tag[m.end():]

# Note: the "nearest existing prior tag" search is done in phases/phase2_fetch.py via the
# compare endpoint (download_diff), NOT via api.github.com, so it stays correct under REST
# rate-limiting (a 429 must never be read as "tag absent"). _decrement_last_int above is the
# shared, engine-agnostic building block for that search.


# ---------------------------------------------------------------------------
# Diff download (tag-based, with local-cache check)
# ---------------------------------------------------------------------------

def download_diff(
    repo: str,
    tag_vuln: str,
    tag_fixed: str,
    output_path: Path,
    local_search_dirs: Optional[list] = None,
    pat: Optional[str] = None,
) -> bool:
    """
    Download the diff between two release tags.

    Checks local_search_dirs for REL_{vuln}_to_REL_{fixed}.diff first.
    Falls back to GitHub compare URL.

    Returns True if a diff is available (pre-existing or freshly downloaded).
    """
    # Check if already downloaded to output_path
    if output_path.exists() and output_path.stat().st_size > 200:
        print(f"  [cache] Using existing diff: {output_path.name}")
        return True

    # Check pre-existing local diff files
    diff_filename = f"{tag_vuln}_to_{tag_fixed}.diff"
    for search_dir in (local_search_dirs or []):
        candidate = Path(search_dir) / diff_filename
        if candidate.exists() and candidate.stat().st_size > 200:
            shutil.copy2(str(candidate), str(output_path))
            lines = output_path.read_text(errors="replace").count("\n")
            print(f"  [local] Copied from {candidate} ({lines:,} lines)")
            return True

    # Fetch from GitHub
    url = f"https://github.com/{repo}/compare/{tag_vuln}...{tag_fixed}.diff"
    print(f"  [fetch] Downloading diff: {tag_vuln}...{tag_fixed}")
    try:
        with httpx.Client(timeout=90, follow_redirects=True, verify=_ssl_context()) as client:
            resp = _get_with_retry(client, url, _headers(pat), label=f"{tag_vuln}...{tag_fixed}")
            resp.raise_for_status()
    except httpx.RequestError as e:
        print(f"  [error] Diff download failed: {e}")
        return False
    except httpx.HTTPStatusError as e:
        print(f"  [error] HTTP {e.response.status_code} for diff URL")
        return False

    content = resp.content
    # GH-2: validate content before writing — GitHub returns 200+HTML for oversized/invalid diffs
    if not content.lstrip().startswith(b"diff --git"):
        preview = content[:120].decode("utf-8", errors="replace")
        print(f"  [error] Response is not a unified diff (starts with: {preview!r})")
        return False

    output_path.write_bytes(content)
    lines = resp.text.count("\n")
    print(f"  [fetch] Diff saved: {output_path.name} ({lines:,} lines, {len(content):,} bytes)")
    return True


# ---------------------------------------------------------------------------
# Source-file download
# ---------------------------------------------------------------------------

def download_source_file(
    repo: str,
    ref: str,
    file_path: str,
    output_path: Path,
    pat: Optional[str] = None,
) -> bool:
    """
    Download one source file from github.com/raw at the given ref (tag or commit hash).
    ref can be a tag (REL_17_1) or a commit hash (for the parent: use hash%5E).
    """
    url = f"{GITHUB_RAW}/{repo}/{ref}/{file_path}"
    try:
        with httpx.Client(timeout=30, verify=_ssl_context()) as client:
            resp = _get_with_retry(client, url, _headers(pat), label=file_path)
            if resp.status_code == 404:
                print(f"  [miss]  404: {file_path} @ {ref}")
                return False
            resp.raise_for_status()
    except httpx.RequestError as e:
        print(f"  [error] {file_path}: {e}")
        return False
    except httpx.HTTPStatusError as e:
        # GH-NEW-B: HTTPStatusError (403/429/500/…) is not a subclass of RequestError;
        # must be caught separately or it propagates to the caller as an unhandled exception
        print(f"  [error] {file_path}: HTTP {e.response.status_code}")
        return False

    # GH-1: validate size BEFORE writing to avoid leaving a corrupt stub file on disk
    size = len(resp.content)
    if size < 20:
        print(f"  [warn]  {output_path.name} suspiciously small ({size} bytes) — may be wrong path")
        return False

    output_path.write_bytes(resp.content)
    lines = resp.text.count("\n")
    print(f"  [fetch] {output_path.name} ({lines:,} lines, {size:,} bytes)")
    return True


# ---------------------------------------------------------------------------
# Diff parsing
# ---------------------------------------------------------------------------

def get_changed_files(diff_text: str, skip_patterns: Optional[list] = None) -> list:
    """
    Extract changed file paths from a unified diff.
    Skips test files, documentation, and migration files by default.

    skip_patterns: plain substring patterns — a path is skipped when any pattern
    string appears as a literal substring of the path.  All provided patterns are
    treated as plain strings, NOT as regex patterns.  Use get_test_files() when
    you need regex-based matching.
    """
    _skip = skip_patterns or [
        "src/test/", "doc/", ".md", "CHANGES", "NEWS", "README",
        "HISTORY", ".txt", "po/", ".po",
    ]
    pattern = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)
    files = []
    for m in pattern.finditer(diff_text):
        path = m.group(2)
        if not any(s in path for s in _skip):
            if path not in files:
                files.append(path)
    return files


# GH-3: directory-prefix strings are escaped so they match literally under re.search();
# true regex patterns (anchored with $ or containing \\) are kept as-is.
_PG_TEST_PATTERNS = [
    re.escape("src/test/regress/sql/"),
    re.escape("src/test/authentication/"),
    re.escape("src/pl/plpgsql/src/expected/"),
    re.escape("src/test/modules/"),
    r"\.t$", r"\.pl$",
]


def get_test_files(diff_text: str, test_patterns: Optional[list] = None) -> list:
    """Extract test/regression files from a diff (for regression coverage analysis).

    test_patterns: per-DB pattern list from db.<module>.TEST_FILE_PATTERNS.
    Defaults to PostgreSQL patterns when not supplied.

    All patterns are passed to re.search() and must be valid Python regex strings.
    Plain directory paths should be wrapped with re.escape() before inclusion so
    literal slashes and dots are not interpreted as regex metacharacters.
    """
    _patterns = test_patterns if test_patterns is not None else _PG_TEST_PATTERNS
    pattern = re.compile(r"^diff --git a/(.+?) b/(.+?)$", re.MULTILINE)
    files = []
    for m in pattern.finditer(diff_text):
        path = m.group(2)
        if any(re.search(p, path) for p in _patterns):
            files.append(path)
    return files


def slice_diff_by_files(diff_text: str, files: list) -> str:
    """
    Return a FOCUSED diff containing only the `diff --git` sections for `files`,
    in the given order.

    Vendor minor releases (PostgreSQL especially) ship the whole release as one
    GitHub compare diff — hundreds of files, >100k lines — of which only a handful
    relate to the CVE. This slices out just the relevant files' sections so the
    analysis step sees the real fix hunks instead of a diff dominated by unrelated
    changes (and does not depend on naive length-based truncation to find them).

    Each file's section runs from its `diff --git a/<p> b/<p>` header up to (but
    not including) the next `diff --git` header or end of text. Paths are matched
    exactly against the new-side path (same a/==b/ assumption as cross_check_file;
    pure renames are not matched). Paths absent from the diff are skipped.
    Deterministic; no network.
    """
    if not files:
        return ""
    sections = []
    seen = set()
    for path in files:
        if path in seen:
            continue
        seen.add(path)
        m = re.search(
            r"^diff --git a/" + re.escape(path) + r" b/" + re.escape(path)
            + r".*?(?=^diff --git |\Z)",
            diff_text, re.DOTALL | re.MULTILINE,
        )
        if m:
            sections.append(m.group(0).rstrip("\n"))
    return ("\n".join(sections) + "\n") if sections else ""


# ---------------------------------------------------------------------------
# File relevance scoring
# ---------------------------------------------------------------------------

_SEC_WEIGHTS: dict = {
    "auth": 10, "acl": 10, "authn": 10, "authz": 10,
    "credential": 8, "password": 8, "passwd": 8,
    "privilege": 8, "security": 8, "crypt": 6,
    "grant": 7, "role": 7, "permission": 7, "login": 7,
    "encrypt": 6, "cert": 5, "ssl": 5, "tls": 5, "token": 5,
    "session": 4, "access": 5, "user": 4,
}

_DESC_STOP_WORDS: frozenset = frozenset({
    "with", "that", "this", "from", "have", "been", "when", "will",
    "they", "into", "also", "than", "more", "some", "such", "used",
    "able", "which", "where", "while", "after", "other", "these",
    "those", "their", "there", "through", "about", "would", "could",
})


def rank_changed_files(
    changed_files: list,
    diff_text: str,
    cve_description: str = "",
) -> list:
    """
    Score and rank changed files by security relevance.
    Returns the same list sorted highest-score-first.

    Three deterministic factors (no LLM calls):
      hunk_size     — lines changed in this file in the diff
      path_score    — security-critical directory/filename patterns
      keyword_score — CVE description words found in the file path
    """
    if not changed_files:
        return changed_files

    # One-pass diff parse: count +/- lines per file
    hunk_sizes: dict = {}
    current: Optional[str] = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            m = re.search(r" b/(.+)$", line)
            current = m.group(1) if m else None
            if current is not None:
                hunk_sizes.setdefault(current, 0)
        elif current is not None:
            if line.startswith(("+", "-")) and not line.startswith(("---", "+++")):
                hunk_sizes[current] = hunk_sizes.get(current, 0) + 1

    # Extract meaningful words from the CVE description
    desc_words: frozenset = frozenset(
        w for w in re.findall(r"[a-z]{4,}", cve_description.lower())
        if w not in _DESC_STOP_WORDS
    ) if cve_description else frozenset()

    def _score(path: str) -> int:
        lower  = path.lower()
        hunk   = min(hunk_sizes.get(path, 0), 200)   # cap so one giant file can't dominate
        path_s = sum(w for kw, w in _SEC_WEIGHTS.items() if kw in lower)
        kw_s   = sum(5 for w in desc_words if w in lower)
        return hunk + path_s * 2 + kw_s

    return sorted(changed_files, key=_score, reverse=True)


def cross_check_file(
    diff_text: str,
    source_file_path: str,
    vuln_content: str,
    fixed_content: str,
) -> tuple:
    """
    Cross-check that vuln/fixed files match the diff's +/- lines.

    Returns (vuln_ok: bool, fixed_ok: bool, details: str).
    vuln_ok  = at least one removed line from the diff exists in vuln_content
    fixed_ok = at least one added line from the diff exists in fixed_content

    From pgsql skill Phase 2: "If a removed line is missing from vuln_, you fetched
    the wrong content — fix the path/ref and refetch before taking any file:line anchor."
    """
    basename = source_file_path.split("/")[-1]

    # Find hunk lines for this file
    file_section = re.search(
        r"diff --git a/" + re.escape(source_file_path) + r" b/" + re.escape(source_file_path)
        + r".*?(?=\ndiff --git|\Z)",
        diff_text, re.DOTALL
    )
    if not file_section:
        return False, False, f"No diff section found for {basename}"

    section = file_section.group(0)
    removed = [l[1:].strip() for l in section.splitlines() if l.startswith("-") and not l.startswith("---")]
    added   = [l[1:].strip() for l in section.splitlines() if l.startswith("+") and not l.startswith("+++")]

    # GH-5: prefer longer lines (len > 30) for sampling; fall back to len > 10;
    # sample up to 8 lines to reduce false-positive vuln_ok/fixed_ok verdicts
    long_removed = [l for l in removed if len(l) > 30]
    long_added   = [l for l in added   if len(l) > 30]
    sample_removed = (long_removed or [l for l in removed if len(l) > 10])[:8]
    sample_added   = (long_added   or [l for l in added   if len(l) > 10])[:8]

    vuln_ok  = any(line in vuln_content  for line in sample_removed)
    fixed_ok = any(line in fixed_content for line in sample_added)

    details = (
        f"removed sample: {sample_removed[:2]}\n"
        f"added sample:   {sample_added[:2]}\n"
        f"vuln_ok={vuln_ok}, fixed_ok={fixed_ok}"
    )
    return vuln_ok, fixed_ok, details


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def write_hashes(paths: list, hash_file: Path, extra_text: str = "") -> None:
    """Write SHA-256 hashes for a list of paths to hash_file.

    Appends to hash_file if it already exists so that multiple calls within
    the same session accumulate all checksums rather than silently discarding
    earlier ones (GH-8).
    """
    lines = []
    for p in paths:
        p = Path(p)
        if p.exists():
            lines.append(f"{sha256_file(p)}  {p.name}")

    content = "\n".join(lines)
    if extra_text:
        content += f"\n\n{extra_text}\n"

    # GH-8: append so a second call in the same session does not overwrite the first
    with hash_file.open("a", encoding="utf-8") as f:
        f.write(content + "\n")
    print(f"  [hash]  {len(lines)} checksums → {hash_file.name}")


# ---------------------------------------------------------------------------
# Commit metadata
# ---------------------------------------------------------------------------

def fetch_commit_message(repo: str, commit_hash: str, pat: Optional[str] = None) -> str:
    """Fetch the commit message from GitHub API."""
    url = f"{GITHUB_API}/repos/{repo}/commits/{commit_hash}"
    try:
        with httpx.Client(timeout=15, verify=_ssl_context()) as client:
            resp = client.get(url, headers=_headers(pat))
            if resp.status_code != 200:
                return ""
            data = resp.json()
            return data.get("commit", {}).get("message", "")
    except httpx.RequestError as e:
        # GH-6: log specific error types rather than swallowing all exceptions silently
        print(f"  [warn]  fetch_commit_message: network error: {e}")
        return ""
    except (ValueError, KeyError, AttributeError) as e:
        print(f"  [warn]  fetch_commit_message: response parse error: {e}")
        return ""
