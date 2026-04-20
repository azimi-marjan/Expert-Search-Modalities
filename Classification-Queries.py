#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build name/topic lexicons (titles+abstracts only for topics) and classify queries
by dominant evidence type (name vs topic) with strengths:

For each of {topic, name}:
  - strong evidence:  all query terms (len>=3) are in that lexicon
  - partial evidence: some, but not all, terms are in that lexicon
  - no evidence:      no terms are in that lexicon

Query label:
  - if strength(name)  > strength(topic) -> "name"
  - if strength(topic) > strength(name)  -> "topic"
  - if equal (including both none)       -> "cannot classify"

Additionally, we compute the 3×3 grid (9 cells) of
(name_evidence_strength × topic_evidence_strength) and print
both counts and percentages over all queries.
"""

import json
import re
import unicodedata
import urllib.parse
from pathlib import Path
from collections import Counter

import pandas as pd

# =======================
# CONFIG – EDIT THESE
# =======================

LOG_CSV_PATH = Path(
    "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/"
    "FaE_log/all-w36-all-filtered-with-sessions.csv"
)

PROFILES_JSON_PATH = Path(
    "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/"
    "FaE_profiles/all-profiles.json"
)

OUT_DIR = Path(
    "/Users/azimim/Library/CloudStorage/OneDrive-TheUniversityofMelbourne/"
    "FaE_log/NameTopicClassifier_DominantEvidence"
)

# =======================
# CONSTANTS
# =======================

# Titles – allowed as name tokens, but EXCLUDED from topic lexicon
ACADEMIC_TITLES = {
    "dr", "prof", "professor", "associate", "associate professor",
    "assistant", "assistant professor", "lecturer", "senior", "emeritus",
    "adjunct", "visiting", "research", "fellow", "dean", "head",
    "school", "faculty", "department", "junior",
}

TITLE_TOKENS = {
    "dr", "prof", "professor", "a/prof", "assoc", "associate", "assistant",
    "mr", "mrs", "ms", "miss", "sir", "dame",
}

# Titles (and similar) that we NEVER want in the topic lexicon
EXCLUDE_FROM_TOPIC_LEXICON = {
    t.lower() for t in (ACADEMIC_TITLES | TITLE_TOKENS)
}

_WORD_RE = re.compile(r"\w+", flags=re.UNICODE)

# =======================
# LABEL HELPER
# =======================

_STRENGTH_ORDER = {"none": 0, "partial": 1, "strong": 2}


def dominant_label(name_strength: str, topic_strength: str) -> str:
    """
    Return label based on dominant evidence type.

    - If strength(name) > strength(topic) → 'name'
    - If strength(topic) > strength(name) → 'topic'
    - If equal (including both 'none')    → 'cannot classify'
    """
    n = _STRENGTH_ORDER.get(name_strength, 0)
    t = _STRENGTH_ORDER.get(topic_strength, 0)

    if n > t:
        return "name"
    elif t > n:
        return "topic"
    else:
        return "cannot classify"


# =======================
# BASIC TEXT UTILITIES
# =======================

def _strip_accents(s: str) -> str:
    """Remove accents / diacritics from a string."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", s)
        if not unicodedata.combining(c)
    )


def tokenize_original(s: str):
    """
    Tokenise to \\w+ preserving ORIGINAL case.
    Used for building lexicons (so we can test first-character case).
    """
    if s is None:
        s = ""
    s = _strip_accents(str(s))
    return _WORD_RE.findall(s)


def extract_text_from_html(html_str):
    """Simple HTML cleaner."""
    if not html_str:
        return ""
    if not isinstance(html_str, str):
        html_str = str(html_str)

    text = re.sub(r"<[^>]+>", " ", html_str)
    text = text.replace("&nbsp;", " ").replace("&amp;", "and")
    text = text.replace("&lt;", "<").replace("&gt;", ">")
    text = text.replace("&quot;", "\"").replace("&apos;", "'")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def safe_get_text(field_value) -> str:
    """Safely get text from profile fields."""
    if field_value is None:
        return ""
    if isinstance(field_value, str):
        return field_value
    return extract_text_from_html(str(field_value))


# =======================
# QUERY NORMALISATION
# =======================

EMAIL_RE = re.compile(r'"?([^"<]+)"?\s*<([^>]+)>\s*$')
PLAIN_EMAIL_RE = re.compile(
    r'\b([A-Za-z0-9._%+-]+)@([A-Za-z0-9.-]+)\.[A-Za-z]{2,}\b'
)
LEADING_JUNK_RE = re.compile(
    r'^\s*(["\'(<*.,-]+|\d+\s*\.\s*|[*-]\s*)?'
)
ORCID_RE = re.compile(r"\b(?:0000-?\d{4}-?\d{4}-?\d{3}[0-9X])\b")
RID_RE = re.compile(
    r"\b(?:rid:?|nif:?|grid:?|ror:?)[- _]?[a-z0-9:/.-]+\b",
    re.I,
)

TITLE_ALIASES = {
    "a/prof": "associate professor", "a/ prof": "associate professor",
    "a/p": "associate professor", "a p": "associate professor",
    "a.pro": "associate professor", "a pro": "associate professor",
    "a prof": "associate professor", "a professor": "associate professor",
    "assoc prof": "associate professor", "associate prof": "associate professor",
    "prof.": "prof", "dr.": "dr",
}

A_PROF_START = re.compile(
    r"^(?:a\s*[/.\s]?\s*(?:p(?:rof(?:essor)?)?|prof|professor))\b",
    re.IGNORECASE,
)
LEADING_LETTER_BULLET = re.compile(r"^[a-z]\s+(?=[a-z])")


def tidy_email_display_or_localpart(q: str) -> str:
    """Turn 'Name <email@x>' or 'email@x' into a cleaner string."""
    q = q.strip()
    m = EMAIL_RE.search(q)
    if m:
        disp, email = m.group(1).strip().strip('"'), m.group(2)
        if disp:
            return disp
        return email.split("@", 1)[0].replace(".", " ").replace("_", " ")
    m2 = PLAIN_EMAIL_RE.search(q)
    if m2:
        return m2.group(1).replace(".", " ").replace("_", " ")
    return q


def remove_machine_ids(s: str) -> str:
    """Replace ORCID etc. with neutral tokens."""
    s = ORCID_RE.sub(" orcid ", s)
    s = RID_RE.sub(" ", s)
    return s


def basic_clean(q: str) -> str:
    """Core cleaning logic for queries."""
    if not q:
        return ""
    s = urllib.parse.unquote_plus(str(q).strip())
    s = s.strip('"').strip("'")
    s = tidy_email_display_or_localpart(s)
    s = remove_machine_ids(s)

    # Normalise a/prof, a prof, etc.
    if A_PROF_START.match(s):
        s = A_PROF_START.sub("associate professor", s)

    s = LEADING_JUNK_RE.sub("", s)
    if LEADING_LETTER_BULLET.match(s):
        s = LEADING_LETTER_BULLET.sub("", s, count=1)

    for k, v in TITLE_ALIASES.items():
        s = re.sub(rf"\b{k}\b", v, s, flags=re.IGNORECASE)

    # Strip long trailing parentheses or clauses
    s = re.sub(r"\s*\([^)]{10,}\)\s*$", "", s)
    s = re.sub(r"\s*,\s*.{6,}$", "", s)

    # Normalise quotes and dashes
    s = s.replace("’", "'").replace("‘", "'").replace("“", "\"").replace("”", "\"")
    s = re.sub(r"[·–—]", "-", s)

    # Remove other punctuation
    s = re.sub(r"[^\w\s'\"-]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def final_norm(q: str) -> str:
    """Full query normalisation: clean + lowercase + strip accents."""
    s = basic_clean(q)
    return _strip_accents(s).lower().strip()


# =======================
# LEXICON BUILDING
# =======================

def load_profiles(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_name_lexicon(profiles):
    """
    Build independent name lexicon:

    - tokens len >= 3 that appear in first/middle/last/preferred names (lowercased)
    - ALL titles are added to the name frequency counter (regardless of length)
    - name_lexicon = ALL tokens present in the counter (including short titles)

    Titles will therefore be in the name lexicon, but we will later
    exclude them explicitly from the topic lexicon.
    """
    counter = Counter()

    for p in profiles:
        contents = p.get("contents") or {}
        first = contents.get("first_name") or ""
        middle = contents.get("middle_name") or ""
        last = contents.get("last_name") or ""
        preferred = contents.get("preferred_name") or ""

        for field in (first, middle, last, preferred):
            for tok in tokenize_original(field):
                tok_norm = tok.lower()
                if len(tok_norm) >= 3:
                    counter[tok_norm] += 1

    # Add ALL titles (no length filter here)
    for t in (ACADEMIC_TITLES | TITLE_TOKENS):
        tok_norm = t.lower()
        counter[tok_norm] += 1

    name_lexicon = set(counter.keys())
    print(f"Name lexicon: {len(name_lexicon):,} tokens (including titles)")

    # Export name lexicon
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    name_rows = [
        {"token": tok, "name_freq": freq}
        for tok, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
    ]
    name_path = OUT_DIR / "name_lexicon_full.csv"
    pd.DataFrame(name_rows).to_csv(name_path, index=False)
    print(f"Name lexicon written to: {name_path}")

    return name_lexicon, counter


def _keep_token_lowercase_first_char(t: str) -> bool:
    """
    For topic lexicon: decide if we keep this token.

    Rule:
      - If first character is a letter and is uppercase -> discard (likely name).
      - Otherwise keep (we will lowercase later), subject to length and stoplist.
    """
    if not t:
        return False
    first = t[0]
    if first.isalpha() and first.isupper():
        return False
    return True


# ---------- NEW: handle dirty authorship_objects ----------

def get_authorship_list(contents):
    """
    Normalise contents['authorship_objects'] into a list of dicts.

    Handles:
      - already a list of dicts -> return as is
      - a single dict           -> wrap as [dict]
      - a JSON-encoded string   -> json.loads and normalise
      - anything else / errors  -> return []
    """
    raw = contents.get("authorship_objects")

    # Case 1: already a list
    if isinstance(raw, list):
        return [x for x in raw if isinstance(x, dict)]

    # Case 2: a single dict
    if isinstance(raw, dict):
        return [raw]

    # Case 3: string containing JSON
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            return []
        try:
            parsed = json.loads(s)
        except json.JSONDecodeError:
            return []

        if isinstance(parsed, list):
            return [x for x in parsed if isinstance(x, dict)]
        if isinstance(parsed, dict):
            return [parsed]
        return []

    # Fallback
    return []


def tokens_from_publication_title(profile):
    """
    Extract topic tokens from contents['authorship_objects'][].publication_title.
    (Currently we keep all tokens, just lowercasing and filtering by length/titles.)
    """
    contents = profile.get("contents", {}) or {}
    publications = get_authorship_list(contents)
    collected = []

    for pub in publications:
        title = safe_get_text(pub.get("publication_title", ""))
        if title:
            collected.extend(
                tokenize_original(extract_text_from_html(title))
            )

    cleaned = []
    for t in collected:
        if not t:
            continue

        if not _keep_token_lowercase_first_char(t):
            continue

        tok_norm = t.lower()
        if len(tok_norm) < 3:
            continue
        if tok_norm in EXCLUDE_FROM_TOPIC_LEXICON:
            continue

        cleaned.append(tok_norm)

    return cleaned


def tokens_from_publication_abstract(profile):
    """
    Extract topic tokens from contents['authorship_objects'][].publication_abstract
    (or 'abstract'/'abstract_text').
    """
    contents = profile.get("contents", {}) or {}
    publications = get_authorship_list(contents)
    collected = []

    for pub in publications:
        if not isinstance(pub, dict):
            continue

        abs_txt = ""
        for key in ("publication_abstract", "abstract", "abstract_text"):
            if key in pub and pub.get(key):
                abs_txt = safe_get_text(pub.get(key))
                break

        if abs_txt:
            collected.extend(
                tokenize_original(extract_text_from_html(abs_txt))
            )

    cleaned = []
    for t in collected:
        if not t:
            continue

        if not _keep_token_lowercase_first_char(t):
            continue

        tok_norm = t.lower()
        if len(tok_norm) < 3:
            continue
        if tok_norm in EXCLUDE_FROM_TOPIC_LEXICON:
            continue

        cleaned.append(tok_norm)

    return cleaned


def build_topic_lexicon(profiles):
    """
    Build independent topic lexicon from publication titles + abstracts ONLY:

    - tokens from titles and abstracts
    - lowercase
    - length >= 3
    - exclude all academic titles / title tokens (EXCLUDE_FROM_TOPIC_LEXICON)

    Topic lexicon is just the set of all such tokens.
    """
    counter = Counter()

    print("Building topic lexicon (titles + abstracts only)...")
    for i, p in enumerate(profiles):
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1}/{len(profiles)} profiles...")

        for tok in tokens_from_publication_title(p):
            counter[tok] += 1
        for tok in tokens_from_publication_abstract(p):
            counter[tok] += 1

    topic_lexicon = set(counter.keys())
    print(f"Topic lexicon: {len(topic_lexicon):,} tokens (titles+abstracts, filtered)")

    # Export topic lexicon
    topic_rows = [
        {"token": tok, "topic_freq": freq}
        for tok, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
    ]
    topic_path = OUT_DIR / "topic_lexicon_full.csv"
    pd.DataFrame(topic_rows).to_csv(topic_path, index=False)
    print(f"Topic lexicon written to: {topic_path}")

    return topic_lexicon, counter


def build_topic_lexicon2(profiles):
    """
    Build independent topic lexicon from publication titles + abstracts ONLY:

    - tokens from titles and abstracts
    - lowercase
    - length >= 3
    - exclude all academic titles / title tokens (EXCLUDE_FROM_TOPIC_LEXICON)
    - JUSTIN'S RULE: drop topic tokens whose frequency is 1 or 2
    """
    counter = Counter()

    print("Building topic lexicon (titles + abstracts only)...")
    for i, p in enumerate(profiles):
        if (i + 1) % 1000 == 0:
            print(f"  Processed {i+1}/{len(profiles)} profiles...")

        for tok in tokens_from_publication_title(p):
            counter[tok] += 1
        for tok in tokens_from_publication_abstract(p):
            counter[tok] += 1

    # ---------- JUSTIN'S RULE: remove rare topic tokens (freq 1 or 2) ----------
    before = len(counter)
    counter = Counter({tok: freq for tok, freq in counter.items() if freq > 2})
    after = len(counter)
    print(
        f"Applied Justin's rule: removed tokens with topic_freq <= 2 "
        f"({before - after:,} tokens dropped; {after:,} remain)"
    )
    # ---------------------------------------------------------------------------

    topic_lexicon = set(counter.keys())
    print(f"Topic lexicon: {len(topic_lexicon):,} tokens (titles+abstracts, filtered)")

    # Export topic lexicon
    topic_rows = [
        {"token": tok, "topic_freq": freq}
        for tok, freq in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
    ]
    topic_path = OUT_DIR / "topic_lexicon_full.csv"
    pd.DataFrame(topic_rows).to_csv(topic_path, index=False)
    print(f"Topic lexicon written to: {topic_path}")

    return topic_lexicon, counter



# =======================
# LOG / QUERY LOADING
# =======================

def load_log_csv(path: Path):
    """Load log and add query_clean (final_norm)."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["query_clean"] = df["query"].map(final_norm)
    return df


# =======================
# ANALYSIS
# =======================

def pct(x, total):
    return 100 * x / total if total > 0 else 0.0


def evidence_strength(present_count: int, total_terms: int) -> str:
    """
    Convert (present_count, total_terms) to 'none' / 'partial' / 'strong'.
    """
    if total_terms == 0:
        return "none"
    if present_count == 0:
        return "none"
    if present_count == total_terms:
        return "strong"
    return "partial"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading profiles...")
    profiles = load_profiles(PROFILES_JSON_PATH)

    print("Building name lexicon...")
    name_lexicon, name_freq = build_name_lexicon(profiles)

    print("Building topic lexicon...")
    topic_lexicon, topic_freq = build_topic_lexicon(profiles)

    # --- Token-level overlaps (just for info) ---
    name_only_tokens = name_lexicon - topic_lexicon
    topic_only_tokens = topic_lexicon - name_lexicon
    both_tokens = name_lexicon & topic_lexicon

    print("\n===== TOKEN-LEVEL OVERLAP =====")
    print(f"Name-only tokens:   {len(name_only_tokens):,}")
    print(f"Topic-only tokens:  {len(topic_only_tokens):,}")
    print(f"Overlap (both):     {len(both_tokens):,}")

    pd.DataFrame(sorted(name_only_tokens), columns=["token"]).to_csv(
        OUT_DIR / "tokens_name_only.csv", index=False
    )
    pd.DataFrame(sorted(topic_only_tokens), columns=["token"]).to_csv(
        OUT_DIR / "tokens_topic_only.csv", index=False
    )

    # Include name/topic frequencies for overlap tokens
    both_rows = []
    for tok in sorted(both_tokens):
        both_rows.append(
            {
                "token": tok,
                "name_freq": name_freq.get(tok, 0),
                "topic_freq": topic_freq.get(tok, 0),
            }
        )
    pd.DataFrame(both_rows).to_csv(
        OUT_DIR / "tokens_both_name_and_topic.csv", index=False
    )

    # ---- Query-level evidence ----
    print("\nLoading log...")
    df = load_log_csv(LOG_CSV_PATH)
    searches = df[df["event"].str.lower() == "search"].copy()
    print(f"Total search events: {len(searches):,}")
    total_q = len(searches)

    name_evidence_strengths = []
    topic_evidence_strengths = []
    name_evidence_flags = []
    topic_evidence_flags = []
    strong_name_flags = []
    strong_topic_flags = []
    labels = []

    for _, row in searches.iterrows():
        q_norm = row["query_clean"]
        # Tokens for classification: len >= 3
        toks = [t for t in _WORD_RE.findall(q_norm) if len(t) >= 3]

        total_terms = len(toks)
        if total_terms == 0:
            n_strength = "none"
            t_strength = "none"
        else:
            in_name = [t for t in toks if t in name_lexicon]
            in_topic = [t for t in toks if t in topic_lexicon]

            n_strength = evidence_strength(len(in_name), total_terms)
            t_strength = evidence_strength(len(in_topic), total_terms)

        name_evidence_strengths.append(n_strength)
        topic_evidence_strengths.append(t_strength)

        name_evidence_flags.append(n_strength != "none")
        topic_evidence_flags.append(t_strength != "none")
        strong_name_flags.append(n_strength == "strong")
        strong_topic_flags.append(t_strength == "strong")

        labels.append(dominant_label(n_strength, t_strength))

    searches["name_evidence_strength"] = name_evidence_strengths
    searches["topic_evidence_strength"] = topic_evidence_strengths
    searches["name_evidence"] = name_evidence_flags
    searches["topic_evidence"] = topic_evidence_flags
    searches["strong_name"] = strong_name_flags
    searches["strong_topic"] = strong_topic_flags
    searches["label"] = labels

    # --------------------------------------------------------
    # NEW: export all queries with strong NAME and no TOPIC
    # --------------------------------------------------------
    mask_strong_name_topic_none = (
        (searches["name_evidence_strength"] == "strong")
        & (searches["topic_evidence_strength"] == "none")
    )
    strong_name_topic_none = searches[mask_strong_name_topic_none].copy()

    strong_name_topic_none_path = (
        OUT_DIR / "queries_strong_name_topic_none.csv"
    )
    strong_name_topic_none.to_csv(strong_name_topic_none_path, index=False)
    print(
        f"\nStrong-name / topic-none queries: "
        f"{len(strong_name_topic_none):,}"
    )
    print(f"Saved to:\n  {strong_name_topic_none_path}")

    # Basic counts by strength
    print("\n===== QUERY-LEVEL EVIDENCE STRENGTHS =====")
    for strength in ("none", "partial", "strong"):
        n_count = int((searches["name_evidence_strength"] == strength).sum())
        t_count = int((searches["topic_evidence_strength"] == strength).sum())
        print(
            f"Name {strength:7}: {n_count:7,} ({pct(n_count, total_q):5.1f}%)   "
            f"Topic {strength:7}: {t_count:7,} ({pct(t_count, total_q):5.1f}%)"
        )

    # Label counts
    print("\n===== QUERY LABEL COUNTS (DOMINANT EVIDENCE) =====")
    for lab in ["name", "topic", "cannot classify"]:
        c = int((searches["label"] == lab).sum())
        print(f"{lab:16}: {c:7,} ({pct(c, total_q):5.1f}%)")

    # ==========================================
    # 3×3 GRID: NAME vs TOPIC EVIDENCE STRENGTH
    # ==========================================
    print("\n===== 3x3 GRID: NAME vs TOPIC EVIDENCE STRENGTH =====")

    strength_order = ["none", "partial", "strong"]

    # Joint counts
    combo_counts = (
        searches
        .groupby(["name_evidence_strength", "topic_evidence_strength"])
        .size()
        .unstack(fill_value=0)
        .reindex(index=strength_order, columns=strength_order, fill_value=0)
    )

    combo_pct = combo_counts / total_q * 100.0

    print("\nCounts (rows: name, cols: topic):")
    print(combo_counts)

    print("\nPercentages of all queries (rows: name, cols: topic):")
    print(combo_pct.round(2))

    # =======================
    #  OUTPUT FILES
    # =======================

    # 1) Full annotated queries with evidence flags & strengths
    annotated_path = OUT_DIR / "queries_with_evidence_flags.csv"
    searches.to_csv(annotated_path, index=False)
    print(f"\nAnnotated queries with evidence flags saved to:\n  {annotated_path}")

    # 2) Classification-ready file in the format you showed
    searches["q_norm_final"] = searches["query_clean"]

    desired_cols = [
        "query",
        "q_norm_final",
        "label",
        "timestamp",
        "ip",
        "session_id",
        "adjacent_profile_click",
        "next_profile_id",
        "_next_event",
        "_next_entity",
        "_next_url",
        "name_evidence_strength",
        "topic_evidence_strength",
    ]
    final_cols = [c for c in desired_cols if c in searches.columns]
    class_path = OUT_DIR / "queries_for_classification.csv"
    searches[final_cols].to_csv(class_path, index=False)
    print(f"Queries for classification saved to:\n  {class_path}")


if __name__ == "__main__":
    main()
