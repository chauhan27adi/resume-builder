"""
Shared guardrails, output format spec, and diff/source trimming utilities.

Every DB-specific prompt module imports from here.

Terminology note: "DB Watcher" and "DTD" (database threat-detection) used throughout these
prompts are ILLUSTRATIVE PLACEHOLDER names for a representative database activity monitor and
its detection rules — an example of the kind of component these rules target, not a specific
shipped product. The "sample rule grammar" is likewise an illustrative example grammar.
"""
import re


GUARDRAILS = """
AUTHORIZED TESTING ONLY. This is authorized defensive security research — CVE
reverse-engineering from public fix commits. All PoCs must be scoped to demonstrating
the flaw only. Do not add mass-targeting, evasion-for-malice, or destructive steps.

NEVER FABRICATE. Every claim must trace to the provided source code, diff, or advisory.
If a fact is unavailable, say "not available in provided artifacts."

Label every claim with its provenance:
  [VENDOR]        — stated in the vendor advisory or fix commit message
  [SOURCE]        — read from the provided vuln_/fixed_ source files (cite file:line)
  [RUNTIME]       — observed against a live server (only if you have runtime output)
  [RECONSTRUCTED] — derived from code-path analysis; no vendor test shipped
  [INFERRED]      — logical derivation; not directly observed
""".strip()


OUTPUT_FORMAT = """
Respond in structured Markdown.
Use ## for top-level section headers, ### for subsections.
Use ```sql, ```c, ```bash for code blocks.
Cite every file reference as file.c:line (REL_tag) — e.g. aclchk.c:334 (REL_17_1).
Be precise and grounded. Do not pad with unnecessary caveats or disclaimers beyond labeling provenance.
""".strip()


# ---------------------------------------------------------------------------
# Verify-step structured-output schemas
#
# Passed as the `response_format` kwarg to NarrationEngine.generate() for the three
# verify calls only (Phase A/B/C verify + their retry-loop re-checks) — never for the
# four main authoring calls, which must stay free-form Markdown prose (the report
# itself). On the Ollama engine this is forwarded to Ollama's `format` field (a JSON
# schema), which constrains the model to emit exactly this shape instead of free text,
# fixing the previous fragile `.startswith("PASS")` substring check (a model that added
# any preamble before the verdict word used to read as a silent FLAG/MISMATCH, triggering
# an unneeded retry). phase3_analyze.py's parser still falls back to the old substring
# check if the response isn't valid JSON, so older cached verify files and any engine
# that doesn't honor `format` keep working unchanged.
# ---------------------------------------------------------------------------

VERIFY_SCHEMA_CONSISTENCY = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["CONSISTENT", "MISMATCH"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}

VERIFY_SCHEMA_PASS_FLAG = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["PASS", "FLAG"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
}


# ---------------------------------------------------------------------------
# Relevance ordering + dynamic (context-aware) budgeting
# ---------------------------------------------------------------------------
# These two mechanisms work together so the prompt never buries the advisory-relevant
# file and large-context models use the room they have:
#   * relevance ordering — reorder diff sections / source files so the file(s) the
#     advisory points at come FIRST, so they survive any trim (engine-independent).
#   * evidence_scale() — derive a budget multiplier from the engine's context window so
#     big-context models (e.g. Mistral) embed the whole diff, while small local windows
#     stay at the proven baseline (scale clamped to >= 1.0, never below today's limits).

_CHARS_PER_TOKEN = 3.5            # conservative (under-fill rather than overflow the window)
_BUDGET_SAFETY_MARGIN = 0.15      # keep ~15% of the window free
_REFERENCE_EVIDENCE_CHARS = 70_000  # approx. baseline evidence size a phase-A prompt embeds
_MAX_EVIDENCE_SCALE = 12.0        # cap so a pathological window can't produce an absurd prompt

# Small stopword set so generic advisory words don't drive the relevance ranking; the
# ranking only REORDERS (never drops) content, so an imperfect list cannot lose evidence.
_RELEVANCE_STOPWORDS = frozenset("""
the and for with via that this from into your are was can not but all any its has had who
what when which while code user data type used uses use free after before only more less than
then them they running run runs object system version server database postgresql mysql mariadb
mongodb allows allow execute executing arbitrary operating creator prepared query outer
invocation entering reentering value values table column index view
""".split())


def _priority_tokens(priority_text: str) -> list:
    """Distinctive lowercased identifier tokens (len >= 4) from the advisory/flow text."""
    if not priority_text:
        return []
    toks = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]{3,}", priority_text.lower())
    return [t for t in dict.fromkeys(toks) if t not in _RELEVANCE_STOPWORDS]


def _relevance_score(path_or_name: str, tokens: list) -> int:
    p = (path_or_name or "").lower()
    return sum(1 for t in tokens if t in p)


def _split_diff_sections(diff_text: str):
    """Split a diff into (preamble, [per-file sections]) on 'diff --git' boundaries."""
    starts = [m.start() for m in re.finditer(r"(?m)^diff --git ", diff_text)]
    if not starts:
        return diff_text, []
    preamble = diff_text[:starts[0]]
    sections = [diff_text[s:(starts[i + 1] if i + 1 < len(starts) else len(diff_text))]
                for i, s in enumerate(starts)]
    return preamble, sections


def _diff_section_path(section: str) -> str:
    m = re.match(r"diff --git a/(\S+) b/(\S+)", section)
    return m.group(2) if m else ""


def reorder_diff_by_relevance(diff_text: str, priority_text: str = "") -> str:
    """Move diff sections whose path matches the advisory to the front (stable otherwise).

    No-op (returns input unchanged) when priority_text is empty or nothing matches, so the
    behaviour without an advisory is exactly as before.
    """
    tokens = _priority_tokens(priority_text)
    if not tokens:
        return diff_text
    preamble, sections = _split_diff_sections(diff_text)
    if not sections:
        return diff_text
    scored = [(_relevance_score(_diff_section_path(s), tokens), i, s)
              for i, s in enumerate(sections)]
    if all(score == 0 for score, _, _ in scored):
        return diff_text                      # nothing matched -> keep original order
    scored.sort(key=lambda t: (-t[0], t[1]))  # highest score first; stable within ties
    return preamble + "".join(s for _, _, s in scored)


def _sources_by_relevance(sources: dict, priority_text: str = ""):
    """Yield (name, content) with advisory-relevant files first (stable otherwise)."""
    items = list(sources.items())
    tokens = _priority_tokens(priority_text)
    if not tokens:
        return items
    scored = [(_relevance_score(name.rsplit(" (", 1)[0], tokens), i, name, content)
              for i, (name, content) in enumerate(items)]
    if all(score == 0 for score, *_ in scored):
        return items
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [(name, content) for _, _, name, content in scored]


def evidence_scale(context_tokens=None, output_tokens: int = 0) -> float:
    """Budget multiplier derived from the engine's context window.

    Returns 1.0 (the static baseline) when the window is unknown or only large enough for
    the baseline, so small/local models and all existing callers are unaffected. Larger
    windows scale the diff/source budgets up, clamped to _MAX_EVIDENCE_SCALE.
    """
    try:
        ctx = int(context_tokens) if context_tokens else 0
        out = int(output_tokens) if output_tokens else 0
    except (TypeError, ValueError):
        return 1.0
    if ctx <= 0:
        return 1.0
    usable = ctx * _CHARS_PER_TOKEN * (1 - _BUDGET_SAFETY_MARGIN) - out * _CHARS_PER_TOKEN
    if usable <= 0:
        return 1.0
    scale = usable / _REFERENCE_EVIDENCE_CHARS
    if scale <= 1.0:
        return 1.0
    return min(scale, _MAX_EVIDENCE_SCALE)


def scaled(base_chars: int, scale: float = 1.0) -> int:
    """Apply an evidence_scale() multiplier to a baseline char limit (never below base)."""
    try:
        s = float(scale)
    except (TypeError, ValueError):
        s = 1.0
    return max(int(base_chars), int(base_chars * s))


# ---------------------------------------------------------------------------
# Diff trimming
# ---------------------------------------------------------------------------

def chunk_diff(diff_text: str, max_chars: int = 24_000, priority_text: str = "") -> str:
    """
    Trim a large diff to its essential changed hunks.
    Keeps diff headers and hunk headers; reduces unchanged context to 5 lines per hunk.
    Inserts a visible marker when context lines between two change blocks are omitted.
    Appends a truncation notice if the result still exceeds max_chars.

    When priority_text (the advisory) is given, advisory-relevant file sections are moved
    to the front FIRST, so the file that matters survives the trim.
    """
    diff_text = reorder_diff_by_relevance(diff_text, priority_text)

    if len(diff_text) <= max_chars:
        return diff_text

    lines = diff_text.splitlines(keepends=True)
    out = []
    ctx_count = 0
    in_hunk = False
    dropping = False  # True while silently skipping excess context between change blocks

    for line in lines:
        if line.startswith(("diff --git", "index ", "--- ", "+++ ", "new file", "deleted file")):
            if dropping:
                out.append(" [...context omitted...]\n")
                dropping = False
            out.append(line)
            in_hunk = False
            ctx_count = 0
        elif line.startswith("@@"):
            if dropping:
                out.append(" [...context omitted...]\n")
                dropping = False
            out.append(line)
            in_hunk = True
            ctx_count = 0
        elif in_hunk and (line.startswith("+") or line.startswith("-")):
            if dropping:
                out.append(" [...context omitted...]\n")
                dropping = False
            out.append(line)
            ctx_count = 0
        elif in_hunk and line.startswith(" "):
            if ctx_count < 5:
                out.append(line)
            else:
                dropping = True
            ctx_count += 1
        else:
            out.append(line)

    if dropping:
        out.append(" [...context omitted...]\n")

    trimmed = "".join(out)
    if len(trimmed) > max_chars:
        cut = trimmed.rfind("\n", 0, max_chars)
        if cut == -1:
            cut = max_chars
        trimmed = trimmed[:cut] + "\n\n[...diff trimmed to fit context window...]\n"
    return trimmed


def trim_source(text: str, max_chars: int = 12_000) -> str:
    """Trim a source file to fit in an LLM context window."""
    if len(text) <= max_chars:
        return text
    cut = text.rfind("\n", 0, max_chars)
    if cut == -1:
        cut = max_chars
    return text[:cut] + "\n\n[...source truncated...]\n"


def extract_around_hunks(
    source_text: str,
    diff_text: str,
    basename: str,
    context_lines: int = 60,
) -> str:
    """
    Extract lines around diff hunks for a specific file, matched by basename.

    Returns a condensed excerpt with [...N lines omitted...] markers instead
    of trimming from the top of the file. Falls back to the full source_text
    if no matching hunks are found for this basename in diff_text.
    """
    # Find the diff section for this file by matching the trailing basename
    file_section = None
    for fm in re.finditer(
        r"^diff --git a/\S+ b/\S+.*?(?=^diff --git |\Z)",
        diff_text, re.MULTILINE | re.DOTALL
    ):
        header_line = fm.group(0).split("\n", 1)[0]
        bm = re.search(r" b/(\S+)$", header_line)
        if bm:
            b_path = bm.group(1)
            if b_path == basename or b_path.endswith("/" + basename):
                file_section = fm.group(0)
                break

    if not file_section:
        return source_text

    # Parse @@ -old_start,old_count +new_start,new_count @@ headers
    hunk_regions: list = []
    for hm in re.finditer(r"^@@ -(\d+)(?:,\d+)? \+(\d+)(?:,(\d+))? @@", file_section, re.MULTILINE):
        # Use the lower of old/new start so we capture the correct region in both files
        line_start = min(int(hm.group(1)), int(hm.group(2)))
        line_count = int(hm.group(3) or "1")
        hunk_regions.append((line_start, line_count))

    if not hunk_regions:
        return source_text

    source_lines = source_text.splitlines()
    total = len(source_lines)

    # Expand each hunk into a window (1-indexed → 0-indexed)
    windows: list = []
    for start, count in hunk_regions:
        lo = max(0, start - 1 - context_lines)
        hi = min(total, start - 1 + count + context_lines)
        windows.append([lo, hi])

    # Merge overlapping windows
    windows.sort()
    merged: list = []
    for lo, hi in windows:
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])

    # Build excerpt with omission markers
    parts: list = []
    prev_end = 0
    for lo, hi in merged:
        if lo > prev_end:
            parts.append(f"[...{lo - prev_end} lines omitted...]")
        parts.extend(source_lines[lo:hi])
        prev_end = hi
    if prev_end < total:
        parts.append(f"[...{total - prev_end} lines omitted...]")

    return "\n".join(parts)


def format_sources(
    sources: dict,
    max_chars: int = 12_000,
    max_total_chars: int = 48_000,
    diff_text: str = "",
    priority_text: str = "",
) -> str:
    """Format {display_name: content} source files for inclusion in an LLM prompt.

    max_chars: per-file character limit
    max_total_chars: combined limit across all files (0 = unlimited)
    diff_text: when provided, uses diff-guided hunk extraction before trimming.
               The file's basename is inferred from the display_name key using the
               "{basename} ({tag})" convention from phase2_fetch.py.
    priority_text: when provided (the advisory), advisory-relevant files are emitted first
               so they survive the max_total_chars cap.
    """
    if not sources:
        return "(no source files available)"
    parts: list[str] = []
    total_used = 0
    for name, content in _sources_by_relevance(sources, priority_text):
        if diff_text:
            basename = name.rsplit(" (", 1)[0]
            guided = extract_around_hunks(content, diff_text, basename)
            trimmed = trim_source(guided, max_chars=max_chars)
        else:
            trimmed = trim_source(content, max_chars=max_chars)
        entry = f"=== {name} ===\n{trimmed}"
        sep = 2 if parts else 0  # len("\n\n") separator between parts
        # `and parts` guarantees at least one file is always emitted: if the first
        # file alone exceeds max_total_chars, keep it (bounded by max_chars) rather
        # than returning only an omission marker (silent total evidence loss).
        if max_total_chars and total_used + sep + len(entry) > max_total_chars and parts:
            omitted = len(sources) - len(parts)
            parts.append(
                f"[...{omitted} file(s) omitted — "
                f"total source limit ({max_total_chars:,} chars) reached...]"
            )
            break
        parts.append(entry)
        total_used += sep + len(entry)
    return "\n\n".join(parts)


def format_sources_fenced(
    sources: dict,
    diff_text: str,
    label: str,
    max_chars: int = 8_000,
    max_total_chars: int = 24_000,
    fence: str = "c",
    priority_text: str = "",
) -> str:
    """Format {display_name: content} sources as fenced code blocks, bounded in total size.

    Preserves the "### {label}: {name}" heading + ```{fence}``` block shape that the
    PostgreSQL prompts rely on, while enforcing BOTH a per-file limit (max_chars) and a
    combined limit across all files (max_total_chars) — the aggregate cap the manual loop
    lacked, which let a many-file CVE grow the prompt past the context window and stall
    CPU-only prefill. Uses diff-guided hunk extraction (extract_around_hunks) so only the
    lines around the changed hunks are embedded. Returns "" for no sources.
    """
    if not sources:
        return ""
    parts: list[str] = []
    total_used = 0
    files_added = 0
    for name, content in _sources_by_relevance(sources, priority_text):
        basename = name.rsplit(" (", 1)[0]
        guided = extract_around_hunks(content, diff_text, basename)
        trimmed = trim_source(guided, max_chars=max_chars)
        entry = f"\n### {label}: {name}\n```{fence}\n{trimmed}\n```\n"
        if max_total_chars and total_used + len(entry) > max_total_chars and files_added:
            omitted = len(sources) - files_added
            parts.append(
                f"\n[...{omitted} more {label.lower()} file(s) omitted — "
                f"total source limit ({max_total_chars:,} chars) reached...]\n"
            )
            break
        parts.append(entry)
        total_used += len(entry)
        files_added += 1
    return "".join(parts)


# ---------------------------------------------------------------------------
# SQL block extraction
# ---------------------------------------------------------------------------

def extract_sql_blocks(text: str) -> list:
    """Extract all ```sql ... ``` fenced code blocks from LLM output."""
    return re.findall(r"```sql\n(.*?)```", text, re.DOTALL)


# These two headings' content is itself a complete, standalone markdown document
# that legitimately uses its own "## "-level headings internally (e.g. "## Rule 1",
# "## Rule 2" inside the rule-signatures file, or nested step headings inside the
# exploit walkthrough). Stopping extraction at the next literal "## " line — the
# normal rule below — would truncate right after that embedded document's own FIRST
# internal heading, silently dropping everything after it. Both are always the LAST
# thing their respective phase's prompt asks for, so they capture to end of text
# instead of stopping at the next same-level heading, in both the exact and lenient
# match attempts below.
_TERMINAL_HEADINGS = {"Exploit Quick-Reference File", "Rule Signatures File Content"}


def extract_section(text: str, heading: str) -> str:
    """
    Pull a section from Markdown LLM output by heading prefix.
    Returns the section content up to the next same-level heading — except for
    _TERMINAL_HEADINGS (see their comment above), which capture to end of text.

    Tries the exact "## <heading>" form first. Falls back to a lenient match that
    tolerates the model dropping the leading '#'s (seen in practice):
      - For a "§N" heading: matches bare "§N" at line start and stops at the next
        top-level "§digit" line (not a "§digit.digit" subsection), OR at one of the
        known non-"§N" sentinel blocks that the prompts place immediately after a
        §N run with no further §N following it — "## VERDICT" after §15/§13/§10,
        "## Rule Signatures File Content" after §11, "## Exploit Quick-Reference
        File" after §8. Without this, a dropped '#' on the LAST §N section would
        swallow that trailing sentinel block's content into it.
      - For any other heading: matches the bare heading text at line start and
        captures to end of text. This is only safe because every current non-"§N"
        heading passed to this function is itself the LAST section its prompt asks
        for — nothing follows it to over-capture. A future non-"§N" heading that is
        NOT guaranteed to be last would need a real boundary added here, not this.
    """
    # Determine heading level
    level = len(re.match(r"^(#+)", heading).group(1)) if re.match(r"^(#+)", heading) else 2
    hashes = "#" * level
    bare = re.sub(r"^#+\s*", "", heading).strip()

    if bare in _TERMINAL_HEADINGS:
        exact_terminal = re.compile(
            r"^" + re.escape(heading) + r"(?=[ \t\r\n]|\Z).*?\n(.*)\Z",
            re.MULTILINE | re.DOTALL
        )
        m = exact_terminal.search(text)
        if m:
            return m.group(1).strip()
    else:
        pattern = re.compile(
            r"^" + re.escape(heading) + r"(?=[ \t\r\n]|\Z).*?\n(.*?)(?=^" + re.escape(hashes) + r" |\Z)",
            re.MULTILINE | re.DOTALL
        )
        m = pattern.search(text)
        if m:
            return m.group(1).strip()

    sec_match = re.match(r"§(\d+)$", bare)
    if sec_match:
        sentinels = r"(?:VERDICT|Exploit Quick-Reference File|Rule Signatures File Content)"
        # §(?!\d+\.\d)\d+ , not §\d+(?!\.\d): the latter lets \d+ backtrack down to
        # fewer digits to dodge the lookahead (e.g. "§11.1" — \d+ shrinks "11" -> "1",
        # then "1.1" no longer starts with a literal dot, so (?!\.\d) wrongly passes).
        # Checking the negative lookahead BEFORE consuming any digits is backtrack-safe.
        lenient = re.compile(
            r"^#{0,6}\s*" + re.escape(bare) + r"(?!\.\d)(?=[ \t:\u2014\-\r\n]|\Z).*?\n"
            r"(.*?)(?=^#{0,6}\s*§(?!\d+\.\d)\d+|^#{0,6}\s*" + sentinels + r"\b|\Z)",
            re.MULTILINE | re.DOTALL
        )
        m2 = lenient.search(text)
        return m2.group(1).strip() if m2 else ""

    lenient_generic = re.compile(
        r"^#{0,6}\s*" + re.escape(bare) + r"(?=[ \t\r\n]|\Z).*?\n(.*)\Z",
        re.MULTILINE | re.DOTALL
    )
    m3 = lenient_generic.search(text)
    return m3.group(1).strip() if m3 else ""


# ---------------------------------------------------------------------------
# Phase B verification
# ---------------------------------------------------------------------------

def build_phase3b_verify_prompt(
    cve_id: str,
    flow_analysis: str,
    poc_text: str,
) -> str:
    """
    One-call PoC verification prompt.
    Checks whether the Phase B PoC targets the correct vulnerability surface
    from Phase A. Returns PASS/FLAG quality signal for the retry loop.
    """
    flow_excerpt = trim_source(flow_analysis, max_chars=2_000)
    poc_excerpt  = trim_source(poc_text, max_chars=2_000)
    return f"""You are a security reviewer checking that a proof-of-concept exploit correctly \
targets the specific vulnerability described in the flow analysis for {cve_id}.

## Vulnerability Surface (Phase A excerpt)
{flow_excerpt}

## PoC Exploit Draft (Phase B excerpt)
{poc_excerpt}

## Task
Does the PoC target the exact vulnerable code path, preconditions, and privilege requirements \
described in the Phase A vulnerability surface above?

Output a single JSON object matching this exact shape — nothing else:
  {{"verdict": "PASS", "reason": "<one sentence confirming the PoC correctly targets the described vulnerability>"}}
  or
  {{"verdict": "FLAG", "reason": "<one sentence describing the specific mismatch between the PoC and the described vulnerability>"}}

Output the JSON object only. Do not repeat the analysis. Do not add headers, code fences, or any other text."""


# ---------------------------------------------------------------------------
# Phase B corrective retry
# ---------------------------------------------------------------------------

def build_phase3b_retry_prompt(
    cve_id: str,
    flow_analysis: str,
    original_poc: str,
    flag_reason: str,
    vuln_sources: dict,
    fixed_sources: dict,
    diff_text: str = "",
    priority_text: str = "",
) -> str:
    """
    Corrective retry prompt for Phase B.
    Feeds the FLAG reason back so the model can produce an aligned PoC.
    Called only when the Phase B verifier returns FLAG.
    diff_text: when provided, enables hunk-guided source extraction.
    """
    _priority    = priority_text or flow_analysis
    flow_excerpt = trim_source(flow_analysis, max_chars=3_000)
    poc_excerpt  = trim_source(original_poc,  max_chars=2_000)
    vuln_text    = format_sources(vuln_sources,  max_chars=6_000, max_total_chars=16_000, diff_text=diff_text, priority_text=_priority)
    fixed_text   = format_sources(fixed_sources, max_chars=6_000, max_total_chars=16_000, diff_text=diff_text, priority_text=_priority)
    return f"""{GUARDRAILS}

You are correcting a proof-of-concept exploit for {cve_id} based on specific reviewer feedback.

## Reviewer Feedback (you MUST address this)
{flag_reason}

## Vulnerability Surface (Phase A — what the PoC must target)
{flow_excerpt}

## Previous PoC Draft (flagged — do NOT reproduce verbatim; correct the identified issue)
{poc_excerpt}

## Vulnerable source ({cve_id} pre-patch)
{vuln_text}

## Fixed source ({cve_id} post-patch)
{fixed_text}

## Task
Produce a corrected PoC that directly addresses the reviewer feedback above.
Target the exact vulnerable code path, preconditions, and privilege requirements \
described in the vulnerability surface.
Preserve any part of the previous draft the feedback above does NOT flag. But if the \
feedback says a required section or block is missing, you MUST add it in full — do not \
just rephrase the existing content while leaving the missing piece out.
Output the corrected PoC only. Do not repeat the feedback or add commentary."""


# ---------------------------------------------------------------------------
# Phase A verification
# ---------------------------------------------------------------------------

def build_phase3a_verify_prompt(
    cve_id: str,
    advisory_text: str,
    diff_text: str,
    flow_analysis: str,
    priority_text: str = "",
) -> str:
    """
    One-call Phase A verification prompt.
    Checks that the flow analysis names a function/file that appears in the diff
    and is consistent with the advisory. Returns CONSISTENT/MISMATCH for the retry loop.

    priority_text keeps the verifier's diff excerpt relevance-ordered the SAME way as the
    phase-A prompt, so the self-check sees the file the analysis is about (no false MISMATCH).
    """
    advisory_excerpt = trim_source(advisory_text, max_chars=2_000)
    flow_excerpt     = trim_source(flow_analysis, max_chars=3_000)
    diff_excerpt     = chunk_diff(diff_text, max_chars=8_000, priority_text=priority_text or advisory_text)
    return f"""You are a security reviewer checking that a vulnerability surface analysis correctly \
identifies the changed code for {cve_id}.

## Advisory (vendor-stated vulnerability)
{advisory_excerpt}

## Diff (what actually changed in the fix — the ground truth)
{diff_excerpt}

## Flow Analysis (Phase A output to verify)
{flow_excerpt}

## Task
Check two things:
1. The file or function named in the flow analysis appears in the diff above.
2. The described flaw (missing check, wrong branch, incorrect condition, etc.) matches \
what the diff actually changed.

Output a single JSON object matching this exact shape — nothing else:
  {{"verdict": "CONSISTENT", "reason": "<one sentence confirming the flow analysis correctly targets the changed code>"}}
  or
  {{"verdict": "MISMATCH", "reason": "<one sentence naming what the flow analysis got wrong vs the diff>"}}

Output the JSON object only. Do not repeat the analysis. Do not add headers, code fences, or any other text."""


# ---------------------------------------------------------------------------
# Phase A corrective retry
# ---------------------------------------------------------------------------

def build_phase3a_retry_prompt(
    cve_id: str,
    advisory_text: str,
    diff_text: str,
    original_analysis: str,
    mismatch_reason: str,
    vuln_sources: dict,
    fixed_sources: dict,
    priority_text: str = "",
) -> str:
    """
    Corrective retry prompt for Phase A.
    Feeds the MISMATCH reason back so the model targets the correct code path.
    Called only when the Phase A verifier returns MISMATCH.
    """
    _priority         = priority_text or advisory_text
    advisory_excerpt  = trim_source(advisory_text,      max_chars=2_000)
    diff_trimmed      = chunk_diff(diff_text,            max_chars=12_000, priority_text=_priority)
    analysis_excerpt  = trim_source(original_analysis,  max_chars=3_000)
    vuln_text         = format_sources(vuln_sources,  max_chars=6_000, max_total_chars=12_000, diff_text=diff_text, priority_text=_priority)
    fixed_text        = format_sources(fixed_sources, max_chars=4_000, max_total_chars=8_000,  diff_text=diff_text, priority_text=_priority)
    return f"""{GUARDRAILS}

You are correcting a vulnerability surface analysis for {cve_id} based on specific reviewer feedback.

## Reviewer Feedback (you MUST address this)
{mismatch_reason}

## Advisory / NVD Metadata
{advisory_excerpt}

## Diff (what actually changed in the fix — this is the ground truth)
{diff_trimmed}

## Previous Flow Analysis (flagged — identify the error and correct it)
{analysis_excerpt}

## Vulnerable source ({cve_id} pre-patch)
{vuln_text}

## Fixed source ({cve_id} post-patch)
{fixed_text}

## Task
Produce a corrected vulnerability surface analysis that directly addresses the reviewer feedback.
Name the exact function, file, and code path shown in the diff.
Reproduce the same section structure as the original analysis (§1 through §10).
Label all claims: [VENDOR], [SOURCE], [INFERRED], or [RECONSTRUCTED].
Output the corrected analysis only. Do not repeat the feedback or add commentary."""


# ---------------------------------------------------------------------------
# Phase C verification
# ---------------------------------------------------------------------------

def build_phase3c_verify_prompt(
    cve_id: str,
    flow_analysis: str,
    poc_text: str,
    rules_text: str,
    db_monitoring_context: str = "",
) -> str:
    """
    One-call DTD rules verifier for Phase C.
    Checks rule grammar correctness and alignment with the vulnerability surface.
    Returns PASS/FLAG quality signal for the retry loop.
    """
    flow_excerpt    = trim_source(flow_analysis,         max_chars=2_000)
    poc_excerpt     = trim_source(poc_text,              max_chars=1_000)
    rules_excerpt   = trim_source(rules_text,            max_chars=3_000)
    context_excerpt = trim_source(db_monitoring_context, max_chars=2_000) if db_monitoring_context else ""

    context_block = (
        f"\n## DB-Specific Grammar Reference\n{context_excerpt}\n"
        if context_excerpt else ""
    )

    return f"""You are a security rule reviewer checking DTD detection rules for {cve_id}.

## Vulnerability Surface (Phase A excerpt)
{flow_excerpt}

## PoC Summary (Phase B excerpt)
{poc_excerpt}
{context_block}
## DTD Rules Draft (Phase C excerpt)
{rules_excerpt}

## Task
FLAG on the FIRST violation you find. Check in this order:
  1. Every STATEMENT CONTAINS / NOT CONTAINS literal is UPPERCASE.
  2. No forbidden wrapper: ACTION ALERT, SEVERITY HIGH, or a RULE "name" {{ }} wrapper —
     the rule grammar reference has no such wrapper; severity is encoded in the action token
     itself (e.g. Alert-High) after ACTION: on the same rule. (STATEMENT LIKE is NOT a
     violation — LIKE is a valid rule-grammar operator; CONTAINS is just preferred.)
  3. If the DB reference above lists forbidden identifiers, none appear in any rule.
     This includes ERROR CODE for any DB whose reference marks it Network-monitoring-only
     with no sniffer fallback (MySQL, MariaDB, Db2, MSSQL) — and, for Oracle, ERROR CODE
     appears only if the rule states the unencrypted-session sniffer-fallback precondition.
  4. ERROR CODE values (if any, and if not already forbidden per #3) are numeric
     integers, not strings. PostgreSQL rules instead use POSTGRES_SQLSTATE = '<code>'
     (string) — do not mix these up.
  5. Parentheses surround any sub-expression that combines AND and OR in the same rule.
  6. Each rule's STATEMENT token targets the actual exploit payload described in Phase A/B,
     not a generic or unrelated SQL pattern.

Output a single JSON object matching this exact shape — nothing else:
  {{"verdict": "PASS", "reason": "<one sentence confirming the rules are well-formed and target the correct surface>"}}
  or
  {{"verdict": "FLAG", "reason": "<one sentence naming the specific violation and which rule it appears in>"}}

Output the JSON object only. Do not repeat the rules. Do not add headers, code fences, or any other text."""


# ---------------------------------------------------------------------------
# Phase C corrective retry
# ---------------------------------------------------------------------------

def build_phase3c_retry_prompt(
    cve_id: str,
    flow_analysis: str,
    poc_text: str,
    original_rules: str,
    flag_reason: str,
    db_monitoring_context: str = "",
) -> str:
    """
    Corrective retry prompt for Phase C.
    Feeds the FLAG reason back so the model can produce corrected rules.
    Called only when the Phase C verifier returns FLAG.
    """
    flow_excerpt    = trim_source(flow_analysis,         max_chars=3_000)
    poc_excerpt     = trim_source(poc_text,              max_chars=2_000)
    rules_excerpt   = trim_source(original_rules,        max_chars=6_000)
    context_excerpt = trim_source(db_monitoring_context, max_chars=2_000) if db_monitoring_context else ""

    context_block = (
        f"\n## DB-Specific Grammar Reference (use this to correct the rules)\n{context_excerpt}\n"
        if context_excerpt else ""
    )

    return f"""{GUARDRAILS}

You are correcting DTD detection rules for {cve_id} based on specific reviewer feedback.

## Reviewer Feedback (you MUST address this)
{flag_reason}

## Vulnerability Surface (Phase A — what the rules must target)
{flow_excerpt}

## PoC Summary (Phase B — the exploit the rules must detect)
{poc_excerpt}
{context_block}
## Previous Rules Draft (flagged — do NOT reproduce verbatim; correct the identified issue)
{rules_excerpt}

## Task
Produce corrected DTD rules that directly address the reviewer feedback above.
- All STATEMENT CONTAINS / NOT CONTAINS literals must be UPPERCASE.
- No forbidden wrapper (ACTION ALERT, SEVERITY HIGH, RULE "name" {{ }} wrapper); severity
  is encoded in the action token itself (e.g. Alert-High) after ACTION: on the same rule.
  STATEMENT LIKE is not itself a violation (CONTAINS is just preferred).
- No forbidden identifiers as listed in the DB-Specific Grammar Reference above — this
  includes ERROR CODE wherever that reference marks it Network-monitoring-only.
- ERROR CODE values, where not forbidden, are numeric integers; PostgreSQL uses
  POSTGRES_SQLSTATE = '<code>' (string).
- Parentheses wrap every sub-expression that mixes AND and OR.
Preserve any part of the previous draft the feedback above does NOT flag. But if the \
feedback says a required section or block is missing (e.g. §11, §12/§13, or the Rule \
Signatures File Content block), you MUST add it in full — do not just rephrase the \
existing content while leaving the missing piece out.
Output the corrected rules only. Do not repeat the feedback or add commentary."""
